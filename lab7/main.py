import argparse
from collections import Counter
import csv
from datetime import datetime
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
PERIODS = [
    ("2010-12-01", "2011-04-01"),
    ("2011-04-01", "2011-08-01"),
    ("2011-08-01", "2011-12-10"),
]
CUSTOMER_COLUMNS = ["customer_id", "number_of_purchases", "total_quantity",
                    "total_spent_pence", "last_purchase_date"]


def integral(value):
    try:
        number = Decimal(str(value).strip())
    except InvalidOperation as error:
        raise ValueError(f"Invalid integer: {value}") from error
    if not number.is_finite() or number != number.to_integral_value():
        raise ValueError(f"Invalid integer: {value}")
    return int(number)


def money_pence(value):
    try:
        number = Decimal(str(value).strip()) * 100
    except InvalidOperation as error:
        raise ValueError(f"Invalid price: {value}") from error
    if not number.is_finite() or number != number.to_integral_value():
        raise ValueError(f"Price is not integral pence: {value}")
    return int(number)


def prepare_transactions(path):
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    if "Unnamed: 0" not in raw.columns:
        raise ValueError("Missing source identity column Unnamed: 0")
    required = {"Unnamed: 0", "InvoiceNo", "StockCode", "Description", "Quantity",
                "InvoiceDate", "UnitPrice", "CustomerID", "Country"}
    if set(raw.columns) != required:
        raise ValueError("Unexpected source columns")
    raw = raw.apply(lambda column: column.str.strip())
    payload = list(raw.columns.drop("Unnamed: 0"))
    stats = {"raw": {
        "rows": len(raw), "columns": len(raw.columns),
        "dtypes": {name: str(dtype) for name, dtype in raw.dtypes.items()},
        "nulls": {name: int((raw[name] == "").sum()) for name in raw},
        "unique_customers": int(raw.loc[raw.CustomerID != "", "CustomerID"].nunique()),
        "unique_invoices": int(raw.InvoiceNo.nunique()),
        "repeated_payload_extras": int(raw.duplicated(payload).sum()),
    }}
    source_ids = raw["Unnamed: 0"].map(integral)
    if raw.empty or source_ids.duplicated().any():
        raise ValueError("Empty source or duplicate source_row_id")
    remaining = pd.Series(True, index=raw.index)
    exclusions = {}
    rules = [
        ("cancelled_invoice", raw.InvoiceNo.str.upper().str.startswith("C")),
        ("missing_customer", raw.CustomerID == ""),
        ("missing_description", raw.Description == ""),
        ("missing_key", (raw[["InvoiceNo", "StockCode", "Country", "InvoiceDate"]]
                         == "").any(axis=1)),
    ]
    for reason, mask in rules:
        exclusions[reason] = int((remaining & mask).sum())
        remaining &= ~mask
    selected = raw.loc[remaining].copy()
    quantity = selected.Quantity.map(integral)
    price = selected.UnitPrice.map(money_pence)
    for reason, mask in [("nonpositive_quantity", quantity <= 0),
                         ("nonpositive_price", price <= 0)]:
        exclusions[reason] = int((remaining.loc[selected.index] & mask).sum())
        remaining.loc[selected.index] &= ~mask
    raw = raw.loc[remaining].copy()
    if raw.empty:
        raise ValueError("No retained purchases")
    stats["exclusions"] = exclusions
    data = pd.DataFrame({
        "source_row_id": raw["Unnamed: 0"].map(integral),
        "transaction_id": raw.InvoiceNo,
        "customer_id": raw.CustomerID.map(integral),
        "purchase_date": pd.to_datetime(raw.InvoiceDate, format="%m/%d/%Y %H:%M"),
        "product_id": raw.StockCode, "description": raw.Description,
        "quantity": raw.Quantity.map(integral),
        "price_pence": raw.UnitPrice.map(money_pence), "country": raw.Country,
    })
    data["amount_pence"] = data.quantity * data.price_pence
    if (data.customer_id <= 0).any():
        raise ValueError("Customer IDs must be positive")
    data = data.sort_values(["purchase_date", "source_row_id"]).reset_index(drop=True)
    stats["retained"] = {"rows": len(data),
                         "repeated_payload_extras": int(data.duplicated(
                             data.columns.drop("source_row_id")).sum())}
    return data, stats


def split_periods(data):
    batches = []
    assigned = pd.Series(0, index=data.index)
    membership = []
    for period, (start, end) in enumerate(PERIODS, 1):
        mask = (data.purchase_date >= start) & (data.purchase_date < end)
        assigned += mask.astype(int)
        batch = data.loc[mask].copy()
        batches.append(batch)
        membership.extend((invoice, period) for invoice in batch.transaction_id.unique())
    if data.empty or not (assigned == 1).all():
        raise ValueError("Purchases outside the three nonoverlapping periods")
    invoices = pd.DataFrame(membership, columns=["invoice", "period"])
    if invoices.groupby("invoice").period.nunique().gt(1).any():
        raise ValueError("An invoice crosses periods")
    return batches


def read_transactions(path):
    return pd.read_csv(path, dtype={"transaction_id": str, "product_id": str},
                       keep_default_na=False, parse_dates=["purchase_date"])


def read_customers(path):
    return pd.read_csv(path, dtype={"total_spent": str}, keep_default_na=False,
                       parse_dates=["last_purchase_date"])


def write_customers(data, path):
    result = data.sort_values("customer_id").reset_index(drop=True).copy()
    result["total_spent"] = result.total_spent_pence.map(
        lambda value: f"{int(value) // 100}.{int(value) % 100:02d}")
    result.to_csv(path, index=False, date_format="%Y-%m-%d %H:%M:%S")


def process_batch(batch_path, state_path, period, log_path):
    batch_path, state_path, log_path = map(Path, (batch_path, state_path, log_path))
    batch = read_transactions(batch_path)
    grouped = batch.groupby("customer_id").agg(
        number_of_purchases=("transaction_id", "nunique"),
        total_quantity=("quantity", "sum"), total_spent_pence=("amount_pence", "sum"),
        last_purchase_date=("purchase_date", "max"))
    previous = (read_customers(state_path).set_index("customer_id")
                if state_path.exists() else pd.DataFrame(columns=CUSTOMER_COLUMNS[1:]))
    existing = set(previous.index)
    new_ids = set(grouped.index) - existing
    updated_ids = set(grouped.index) & existing
    # старі пакети тут не відкриваєм, тільки збережений стан
    if previous.empty:
        current = grouped.reset_index()
    else:
        combined = pd.concat([previous[CUSTOMER_COLUMNS[1:]], grouped])
        current = combined.groupby(level=0).agg({
            "number_of_purchases": "sum", "total_quantity": "sum",
            "total_spent_pence": "sum", "last_purchase_date": "max"}).reset_index()
    write_customers(current, state_path)
    snapshot = state_path.with_name(f"customers_period_{period}.csv")
    write_customers(current, snapshot)
    event = {
        "period": period, "filename": batch_path.name,
        "interval_start": PERIODS[period - 1][0],
        "interval_end_exclusive": PERIODS[period - 1][1],
        "date_min": str(batch.purchase_date.min()) if len(batch) else None,
        "date_max": str(batch.purchase_date.max()) if len(batch) else None,
        "rows": len(batch), "invoices": int(batch.transaction_id.nunique()),
        "batch_customers": len(grouped), "new_customers": len(new_ids),
        "updated_customers": len(updated_ids), "customers_after": len(current),
        "quantity": int(batch.quantity.sum()), "amount_pence": int(batch.amount_pence.sum()),
        "executed_at": datetime.now().astimezone().isoformat(), "status": "SUCCESS",
        "snapshot": str(snapshot.resolve()),
    }
    with log_path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(event, ensure_ascii=False) + "\n")
    return event


def full_reference(source_path):
    customers, source_ids, invoices = {}, Counter(), set()
    total_quantity = total_pence = 0
    # контроль рахуєм окремим шляхом із сирого csv
    with Path(source_path).open(encoding="utf-8-sig", newline="") as stream:
        for original in csv.DictReader(stream):
            row = {key: value.strip() for key, value in original.items()}
            if (row["InvoiceNo"].upper().startswith("C") or not row["CustomerID"]
                    or not row["Description"]
                    or any(not row[key] for key in
                           ("InvoiceNo", "StockCode", "Country", "InvoiceDate"))):
                continue
            quantity = int(Decimal(row["Quantity"]))
            pence = int(Decimal(row["UnitPrice"]) * Decimal("100"))
            if quantity <= 0 or pence <= 0:
                continue
            customer = int(Decimal(row["CustomerID"]))
            timestamp = datetime.strptime(row["InvoiceDate"], "%m/%d/%Y %H:%M")
            source = int(row.get("Unnamed: 0", row.get("", "")))
            entry = customers.setdefault(customer, {"invoices": set(), "quantity": 0,
                                                   "pence": 0, "last": timestamp})
            entry["invoices"].add(row["InvoiceNo"])
            entry["quantity"] += quantity
            entry["pence"] += quantity * pence
            entry["last"] = max(entry["last"], timestamp)
            invoices.add(row["InvoiceNo"])
            source_ids[source] += 1
            total_quantity += quantity
            total_pence += quantity * pence
    result = pd.DataFrame([
        [customer, len(values["invoices"]), values["quantity"], values["pence"], values["last"]]
        for customer, values in sorted(customers.items())], columns=CUSTOMER_COLUMNS)
    totals = {"rows": sum(source_ids.values()), "invoices": len(invoices),
              "customers": len(customers), "quantity": total_quantity,
              "amount_pence": total_pence}
    return result, source_ids, totals


def records(data):
    return json.loads(data.to_json(orient="records", date_format="iso"))


def run(source_path=ROOT / "task/data_student_rfm1.csv", output_dir=ROOT / "processed"):
    source_path, output_dir = Path(source_path), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data, preparation = prepare_transactions(source_path)
    batches = split_periods(data)
    paths = []
    for period, batch in enumerate(batches, 1):
        path = output_dir / f"transactions_period_{period}.csv"
        batch.to_csv(path, index=False, date_format="%Y-%m-%d %H:%M:%S")
        paths.append(path)
    state, log = output_dir / "customers_current.csv", output_dir / "processing.log"
    state.unlink(missing_ok=True)
    log.unlink(missing_ok=True)
    for period, path in enumerate(paths, 1):
        process_batch(path, state, period, log)
    changes = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    changes_path = output_dir / "changes_summary.csv"
    pd.DataFrame(changes).to_csv(changes_path, index=False)

    # повна перевірка вже після всіх інкрементальних кроків
    reference, expected_ids, totals = full_reference(source_path)
    full_path = output_dir / "customers_full.csv"
    write_customers(reference, full_path)
    current = read_customers(state).sort_values("customer_id").reset_index(drop=True)
    reference = reference.sort_values("customer_id").reset_index(drop=True)
    equality = {}
    for name in CUSTOMER_COLUMNS:
        equality[name] = current[name].equals(reference[name])
    equality["total_spent"] = current.total_spent.map(money_pence).equals(
        reference.total_spent_pence)
    actual_ids = Counter()
    for path in paths:
        actual_ids.update(read_transactions(path).source_row_id)
    equality["source_id_multiplicities"] = actual_ids == expected_ids
    equality["all_fields"] = all(equality.values())
    if not equality["all_fields"]:
        raise AssertionError(equality)
    summary = {
        "input": str(source_path.resolve()),
        "input_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "scope": "gross positive GBP purchases by known customers, not company/net revenue",
        "purchase_frequency": "distinct InvoiceNo per customer; invoices cannot cross periods",
        "money": "original decimal strings -> exact integer pence; GBP only for presentation",
        "preparation": preparation, "periods": PERIODS, "changes": changes,
        "totals": totals, "customer_head": records(current.head(10)), "equality": equality,
        "reference": {"method": "csv.DictReader + Decimal + invoice sets",
                      "phase": "separate full-source validation after incremental processing"},
        "paths": {"transactions": [str(path.resolve()) for path in paths],
                  "snapshots": [item["snapshot"] for item in changes],
                  "customers_current": str(state.resolve()), "customers_full": str(full_path.resolve()),
                  "processing_log": str(log.resolve()), "changes_summary": str(changes_path.resolve())},
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "task/data_student_rfm1.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "processed")
    args = parser.parse_args()
    result = run(args.input, args.output)
    print(pd.DataFrame(result["changes"])[[
        "period", "rows", "invoices", "new_customers", "updated_customers",
        "customers_after", "amount_pence"]].to_string(index=False))
    print(json.dumps({"totals": result["totals"], "equality": result["equality"]}))
