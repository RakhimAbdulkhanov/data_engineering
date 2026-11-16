import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sqlite3

import pandas as pd


ROOT = Path(__file__).resolve().parent
TABLES = ["Dim_Date", "Dim_Product", "Dim_Country", "Fact_Sales", "Loaded_Files"]
MONTHLY_SQL = """
SELECT d.year, d.month, SUM(f.amount_pence) AS amount_pence
FROM Fact_Sales AS f
JOIN Dim_Date AS d ON f.date = d.date
GROUP BY d.year, d.month
ORDER BY d.year, d.month
"""
COUNTRY_SQL = """
SELECT c.country, SUM(f.amount_pence) AS amount_pence
FROM Fact_Sales AS f
JOIN Dim_Country AS c ON f.country = c.country
GROUP BY c.country
ORDER BY amount_pence DESC, c.country
"""
DESCRIPTION_SQL = """
SELECT p.description, SUM(f.amount_pence) AS amount_pence
FROM Fact_Sales AS f
JOIN Dim_Product AS p ON f.product_id = p.product_id
GROUP BY p.description
ORDER BY amount_pence DESC, p.description
"""
TOP3_SQL = """
SELECT p.product_id, p.description, SUM(f.amount_pence) AS amount_pence
FROM Fact_Sales AS f
JOIN Dim_Product AS p ON f.product_id = p.product_id
GROUP BY p.product_id, p.description
ORDER BY amount_pence DESC, p.product_id
LIMIT 3
"""


def connect(path):
    connection = sqlite3.connect(path)
    connection.executescript((ROOT / "schema.sql").read_text(encoding="utf-8"))
    return connection


def read_batch(path):
    integers = ["source_row_id", "customer_id", "quantity", "price_pence", "amount_pence"]
    dtypes = {name: "int64" for name in integers}
    dtypes.update({"transaction_id": "str", "product_id": "str",
                   "description": "str", "country": "str"})
    data = pd.read_csv(path, dtype=dtypes, keep_default_na=False,
                       parse_dates=["purchase_date"])
    return data


def canonical_products(paths):
    data = pd.concat([read_batch(path) for path in paths], ignore_index=True)
    data["description"] = data.description.str.strip()
    data = data.loc[data.description != ""].sort_values(["purchase_date", "source_row_id"])
    return data.drop_duplicates("product_id", keep="last").set_index(
        "product_id").description.to_dict()


def reference_products(paths):
    latest = {}
    for path in paths:
        with Path(path).open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                label = row["description"].strip()
                order = (datetime.strptime(row["purchase_date"], "%Y-%m-%d %H:%M:%S"),
                         int(row["source_row_id"]))
                product = row["product_id"]
                if label and (product not in latest or order > latest[product][0]):
                    latest[product] = (order, label)
    return {product: value[1] for product, value in latest.items()}


def query_records(connection, query):
    cursor = connection.execute(query)
    names = [column[0] for column in cursor.description]
    return [dict(zip(names, row)) for row in cursor.fetchall()]


def snapshot(connection):
    return {
        "counts": {name: connection.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0]
                   for name in TABLES},
        "amount_pence": connection.execute(
            "SELECT COALESCE(SUM(amount_pence), 0) FROM Fact_Sales").fetchone()[0],
        "monthly": query_records(connection, MONTHLY_SQL),
        "ledger": query_records(connection, "SELECT * FROM Loaded_Files ORDER BY filename"),
    }


def load_file(connection, path, products, fail_at=None):
    path = Path(path)
    if connection.execute("SELECT 1 FROM Loaded_Files WHERE filename = ?",
                          (path.name,)).fetchone():
        return False
    data = read_batch(path)
    with connection:
        dates = sorted(set(data.purchase_date.dt.strftime("%Y-%m-%d")))
        connection.executemany("INSERT OR IGNORE INTO Dim_Date VALUES (?, ?, ?)",
                               [(date, int(date[5:7]), int(date[:4])) for date in dates])
        connection.executemany("INSERT OR IGNORE INTO Dim_Product VALUES (?, ?)",
                               [(product, products[product]) for product in sorted(
                                   data.product_id.unique())])
        connection.executemany("INSERT OR IGNORE INTO Dim_Country VALUES (?)",
                               [(country,) for country in sorted(data.country.unique())])
        if fail_at == "after_dimensions":
            raise RuntimeError("Injected failure after dimensions")
        facts = [
            (int(row.source_row_id), row.transaction_id, str(row.purchase_date),
             row.purchase_date.strftime("%Y-%m-%d"), row.product_id, row.country,
             int(row.quantity), int(row.price_pence), int(row.amount_pence))
            for row in data.itertuples(index=False)]
        connection.executemany("INSERT INTO Fact_Sales VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", facts)
        if fail_at == "after_facts":
            raise RuntimeError("Injected failure after facts")
        connection.execute("INSERT INTO Loaded_Files VALUES (?, ?)",
                           (path.name, datetime.now().astimezone().isoformat()))
        if fail_at == "after_ledger":
            raise RuntimeError("Injected failure after ledger")
    return True


def analytics(connection):
    return {"country_totals": query_records(connection, COUNTRY_SQL),
            "description_totals": query_records(connection, DESCRIPTION_SQL),
            "top3_products": query_records(connection, TOP3_SQL)}


def source_reference(paths, products):
    monthly, countries, descriptions, product_totals = (defaultdict(int) for _ in range(4))
    ids, facts = Counter(), Counter()
    dates, product_ids, country_keys = set(), set(), set()
    quantity = amount = rows = 0
    for path in paths:
        with Path(path).open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                timestamp = datetime.strptime(row["purchase_date"], "%Y-%m-%d %H:%M:%S")
                units, pence = int(row["quantity"]), int(row["price_pence"])
                value = units * pence
                if int(row["amount_pence"]) != value:
                    raise ValueError("Source amount differs from quantity * price_pence")
                source = int(row["source_row_id"])
                product, country = row["product_id"], row["country"]
                monthly[(timestamp.year, timestamp.month)] += value
                countries[country] += value
                descriptions[products[product]] += value
                product_totals[product] += value
                ids[source] += 1
                date = timestamp.strftime("%Y-%m-%d")
                facts[(source, row["transaction_id"], str(timestamp), date, product,
                       country, units, pence, value)] += 1
                dates.add(date)
                product_ids.add(product)
                country_keys.add(country)
                quantity += units
                amount += value
                rows += 1
    return {
        "rows": rows, "quantity": quantity, "amount_pence": amount,
        "monthly": [{"year": key[0], "month": key[1], "amount_pence": value}
                    for key, value in sorted(monthly.items())],
        "counts": {"Dim_Date": len(dates), "Dim_Product": len(product_ids),
                   "Dim_Country": len(country_keys), "Fact_Sales": rows,
                   "Loaded_Files": len(paths)},
        "country_totals": [{"country": key, "amount_pence": value}
                           for key, value in sorted(countries.items(), key=lambda x: (-x[1], x[0]))],
        "description_totals": [{"description": key, "amount_pence": value}
                               for key, value in sorted(descriptions.items(),
                                                        key=lambda x: (-x[1], x[0]))],
        "top3_products": [{"product_id": key, "description": products[key], "amount_pence": value}
                          for key, value in sorted(product_totals.items(),
                                                   key=lambda x: (-x[1], x[0]))[:3]],
    }, ids, facts


def reconcile(connection, paths, products):
    source, ids, facts = source_reference(paths, products)
    actual = snapshot(connection)
    analysis = analytics(connection)
    actual_ids = Counter(dict(connection.execute(
        "SELECT source_row_id, COUNT(*) FROM Fact_Sales GROUP BY source_row_id").fetchall()))
    actual_facts = Counter(connection.execute("SELECT * FROM Fact_Sales").fetchall())
    equality = {
        "rows": actual["counts"]["Fact_Sales"] == source["rows"],
        "quantity": connection.execute("SELECT SUM(quantity) FROM Fact_Sales").fetchone()[0]
                    == source["quantity"],
        "amount_pence": actual["amount_pence"] == source["amount_pence"],
        "monthly": actual["monthly"] == source["monthly"],
        "all_table_counts": actual["counts"] == source["counts"],
        "source_id_multiplicities": actual_ids == ids, "all_fact_values": actual_facts == facts,
        "foreign_keys": not connection.execute("PRAGMA foreign_key_check").fetchall(),
    }
    for name in analysis:
        equality[name] = analysis[name] == source[name]
    equality["current_product_labels"] = dict(connection.execute(
        "SELECT product_id, description FROM Dim_Product").fetchall()) == {
            row[4]: products[row[4]] for row in facts}
    if not all(equality.values()):
        raise AssertionError(equality)
    return {"method": "csv.DictReader + Python integer multiplication and independent dictionaries",
            "source": source, "equality": equality}


def run(paths=None, database=ROOT / "sales_dwh.db", output_dir=ROOT / "processed", reset=False):
    paths = [Path(path) for path in (paths if paths is not None else [
        ROOT.parent / "lab7/processed" / f"transactions_period_{period}.csv"
        for period in range(1, 4)])]
    if len(paths) != 3 or len({path.name for path in paths}) != 3:
        raise ValueError("Three distinct immutable batch filenames are required")
    database, output_dir = Path(database), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    products = canonical_products(paths)
    if products != reference_products(paths):
        raise AssertionError("Independent product labels differ")
    products_path = output_dir / "canonical_products.csv"
    pd.DataFrame(sorted(products.items()), columns=["product_id", "description"]).to_csv(
        products_path, index=False)
    source_batches = []
    for path in paths:
        reference, _, _ = source_reference([path], products)
        source_batches.append({"filename": path.name, "rows": reference["rows"],
                               "amount_pence": reference["amount_pence"],
                               "monthly": reference["monthly"],
                               "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    if reset:
        database.unlink(missing_ok=True)
    proof = connect(":memory:")
    try:
        load_file(proof, paths[0], products)
        before_failure = snapshot(proof)
        try:
            load_file(proof, paths[1], products, fail_at="after_ledger")
        except RuntimeError as error:
            failure = str(error)
        else:
            raise AssertionError("Rollback injection did not fail")
        after_failure = snapshot(proof)
        rollback = {"injected_at": "after_ledger", "error": failure,
                    "database": "isolated in-memory SQLite, same real input batches",
                    "before": before_failure, "after": after_failure,
                    "unchanged": before_failure == after_failure}
        if not rollback["unchanged"]:
            raise AssertionError("Rollback changed warehouse tables")
    finally:
        proof.close()
    connection = connect(database)
    try:
        initial = snapshot(connection)
        stages = []
        for period, path in enumerate(paths, 1):
            before = snapshot(connection)
            loaded = load_file(connection, path, products)
            after = snapshot(connection)
            # при повторному запуску в базі вже можуть бути всі три пакети
            names = {entry["filename"] for entry in after["ledger"]}
            loaded_paths = [item for item in paths if item.name in names]
            controls = reconcile(connection, loaded_paths, products)
            monthly_path = output_dir / f"monthly_period_{period}.csv"
            pd.DataFrame(after["monthly"]).to_csv(monthly_path, index=False)
            stages.append({"period": period, "filename": path.name, "loaded": loaded,
                           "source": source_batches[period - 1], "before": before,
                           "after": after, "controls": controls,
                           "monthly_csv": str(monthly_path.resolve())})
        before_replay = snapshot(connection)
        replay_loaded = load_file(connection, paths[1], products)
        after_replay = snapshot(connection)
        replay = {"filename": paths[1].name, "loaded": replay_loaded,
                  "before": before_replay, "after": after_replay,
                  "unchanged": before_replay == after_replay}
        if replay_loaded or not replay["unchanged"]:
            raise AssertionError("Same-file replay changed the warehouse")
        analysis = analytics(connection)
        csv_paths = {}
        for name, values in analysis.items():
            path = output_dir / f"{name}.csv"
            pd.DataFrame(values).to_csv(path, index=False)
            csv_paths[name] = str(path.resolve())
        controls = reconcile(connection, paths, products)
        summary = {
            "database": str(database.resolve()), "reset_requested": reset,
            "scope": "gross positive GBP purchases by known customers, not company/net revenue",
            "adaptation": {"City": "actual Country", "category": "actual canonical description, not a category",
                           "product_identity": "StockCode, never description",
                           "labels": "last nonempty trimmed description by timestamp then numeric source_row_id; frozen before loads; retrospective current labels, not historical SCD"},
            "replay_assumption": "filenames are immutable; ledger skips same file, not shared events in different files; overlapping source_row_id fails",
            "initial": initial, "stages": stages, "source_batches": source_batches,
            "final": after_replay, "ledger": after_replay["ledger"], "replay": replay,
            "rollback": rollback, "independent_product_labels_equal": True,
            "country_totals": analysis["country_totals"],
            "description_top10": analysis["description_totals"][:10],
            "description_total_groups": len(analysis["description_totals"]),
            "top3_products": analysis["top3_products"], "controls": controls,
            "paths": {"input_batches": [str(path.resolve()) for path in paths],
                      "canonical_products": str(products_path.resolve()), **csv_paths,
                      "monthly_stages": [item["monthly_csv"] for item in stages]},
        }
        (output_dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        return summary
    finally:
        connection.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true")
    parser.add_argument("--database", type=Path, default=ROOT / "sales_dwh.db")
    parser.add_argument("--output", type=Path, default=ROOT / "processed")
    parser.add_argument("--batches", type=Path, nargs=3)
    args = parser.parse_args()
    result = run(args.batches, args.database, args.output, args.reset)
    for stage in result["stages"]:
        print(json.dumps({"period": stage["period"], "loaded": stage["loaded"],
                          "counts": stage["after"]["counts"]}))
        print(pd.DataFrame(stage["after"]["monthly"]).to_string(index=False))
    print(json.dumps({"amount_pence": result["final"]["amount_pence"],
                      "replay_unchanged": result["replay"]["unchanged"],
                      "equality": result["controls"]["equality"]}))
