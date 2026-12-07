from datetime import datetime, timezone
from pathlib import Path
import sqlite3

import pandas as pd

from pipeline.config import DB_PATH, SCHEMA_SQL

TABLES = ["Dim_Date", "Dim_Product", "Dim_Country", "Dim_Currency", "Fact_Sales", "Loaded_Files"]


def connect_dwh(db_path=DB_PATH, schema_sql=SCHEMA_SQL):
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.executescript(Path(schema_sql).read_text(encoding="utf-8"))
    return conn


def load_period_to_dwh(state, db_path=DB_PATH, schema_sql=SCHEMA_SQL):
    conn = connect_dwh(db_path=db_path, schema_sql=schema_sql)
    filename = state["source_filename"]
    period_id = int(state["period_id"])
    branch_taken = state.get("branch_executed", state.get("branch", "unknown"))

    try:
        # перевіряєм журнал Loaded_Files для ідемпотентності
        exists = conn.execute(
            "SELECT 1 FROM Loaded_Files WHERE filename = ?", (filename,)
        ).fetchone()
        if exists:
            counts = _table_counts(conn)
            return {
                **state,
                "dwh_path": str(db_path),
                "dwh_already_loaded": True,
                "dwh_rows_loaded": 0,
                "dwh_counts": counts,
            }

        df = pd.read_parquet(state["enriched_parquet"])
        rates = state["fx_rates"]
        rate_date = state["fx_rate_date"]

        # берем останній непорожній опис для кожного товару в межах пакета
        prod_map = (
            df.sort_values(["purchase_date", "source_row_id"])
            .drop_duplicates("product_id", keep="last")
            .set_index("product_id")["description"]
            .to_dict()
        )

        with conn:
            dates = sorted(set(df["purchase_date"].dt.strftime("%Y-%m-%d")))
            conn.executemany(
                "INSERT OR IGNORE INTO Dim_Date (date, month, year, period_id) VALUES (?, ?, ?, ?)",
                [(d, int(d[5:7]), int(d[:4]), period_id) for d in dates],
            )
            conn.executemany(
                """
                INSERT INTO Dim_Product (product_id, description) VALUES (?, ?)
                ON CONFLICT(product_id) DO UPDATE SET description = excluded.description
                """,
                [(pid, desc) for pid, desc in sorted(prod_map.items())],
            )
            conn.executemany(
                "INSERT OR IGNORE INTO Dim_Country (country) VALUES (?)",
                [(c,) for c in sorted(df["country"].unique())],
            )

            currency_rows = [("UAH", 1.0, rate_date)] + [
                (cc, float(val), rate_date) for cc, val in sorted(rates.items())
            ]
            conn.executemany(
                """
                INSERT INTO Dim_Currency (currency_code, rate_to_uah, rate_date) VALUES (?, ?, ?)
                ON CONFLICT(currency_code) DO UPDATE SET
                    rate_to_uah = excluded.rate_to_uah,
                    rate_date = excluded.rate_date
                """,
                currency_rows,
            )

            facts = [
                (
                    int(r.source_row_id),
                    str(r.transaction_id),
                    int(r.customer_id),
                    str(r.purchase_date),
                    r.purchase_date.strftime("%Y-%m-%d"),
                    str(r.product_id),
                    str(r.country),
                    period_id,
                    int(r.quantity),
                    int(r.price_pence),
                    int(r.amount_pence),
                )
                for r in df.itertuples(index=False)
            ]
            conn.executemany(
                """
                INSERT INTO Fact_Sales (
                    source_row_id, transaction_id, customer_id, purchase_date,
                    date, product_id, country, period_id, quantity, price_pence, amount_pence
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                facts,
            )

            conn.execute(
                """
                INSERT INTO Loaded_Files (filename, period_id, branch_taken, rows_loaded, loaded_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    filename,
                    period_id,
                    branch_taken,
                    len(facts),
                    datetime.now(timezone.utc).isoformat(),
                ),
            )

        counts = _table_counts(conn)
        return {
            **state,
            "dwh_path": str(db_path),
            "dwh_already_loaded": False,
            "dwh_rows_loaded": len(facts),
            "dwh_counts": counts,
        }
    finally:
        conn.close()


def _table_counts(conn):
    return {
        name: conn.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0]
        for name in TABLES
    }


def get_fx_multiplier(conn, currency="GBP"):
    # множник переведення з gbp у вибрану валюту прямо з таблиці Dim_Currency
    rows = dict(conn.execute("SELECT currency_code, rate_to_uah FROM Dim_Currency").fetchall())
    if currency == "GBP":
        return 1.0
    if currency == "UAH":
        return rows["GBP"]
    return rows["GBP"] / rows[currency]


def query_dwh_analytics(db_path=DB_PATH, max_period=3, currency="GBP", country="Всі країни"):
    conn = sqlite3.connect(db_path)
    try:
        mult = get_fx_multiplier(conn, currency)
        where_clauses = ["f.period_id <= ?"]
        params = [int(max_period)]
        if country != "Всі країни":
            where_clauses.append("f.country = ?")
            params.append(country)
        where_sql = " AND ".join(where_clauses)

        kpi_row = conn.execute(
            f"""
            SELECT
                COALESCE(SUM(f.amount_pence), 0) AS total_pence,
                COUNT(DISTINCT f.transaction_id) AS orders_count,
                COUNT(DISTINCT f.customer_id) AS customers_count,
                COUNT(*) AS line_items
            FROM Fact_Sales AS f
            WHERE {where_sql}
            """,
            params,
        ).fetchone()

        total_rev = (kpi_row[0] / 100.0) * mult
        orders_cnt = int(kpi_row[1])
        customers_cnt = int(kpi_row[2])
        avg_check = total_rev / orders_cnt if orders_cnt > 0 else 0.0

        monthly = pd.read_sql_query(
            f"""
            SELECT
                printf('%04d-%02d', d.year, d.month) AS year_month,
                d.period_id,
                SUM(f.amount_pence) / 100.0 * ? AS revenue,
                COUNT(DISTINCT f.transaction_id) AS orders
            FROM Fact_Sales AS f
            JOIN Dim_Date AS d ON f.date = d.date
            WHERE {where_sql}
            GROUP BY d.year, d.month, d.period_id
            ORDER BY d.year, d.month
            """,
            conn,
            params=[mult] + params,
        )

        top_products = pd.read_sql_query(
            f"""
            SELECT
                p.description,
                SUM(f.amount_pence) / 100.0 * ? AS revenue,
                SUM(f.quantity) AS units_sold
            FROM Fact_Sales AS f
            JOIN Dim_Product AS p ON f.product_id = p.product_id
            WHERE {where_sql}
            GROUP BY p.product_id, p.description
            ORDER BY revenue DESC
            LIMIT 10
            """,
            conn,
            params=[mult] + params,
        )

        countries = pd.read_sql_query(
            """
            SELECT
                c.country,
                SUM(f.amount_pence) / 100.0 * ? AS revenue,
                COUNT(DISTINCT f.transaction_id) AS orders
            FROM Fact_Sales AS f
            JOIN Dim_Country AS c ON f.country = c.country
            WHERE f.period_id <= ?
            GROUP BY c.country
            ORDER BY revenue DESC
            """,
            conn,
            params=[mult, int(max_period)],
        )

        loaded_files = pd.read_sql_query(
            "SELECT filename, period_id, branch_taken, rows_loaded, loaded_at FROM Loaded_Files ORDER BY period_id",
            conn,
        )

        all_countries = [
            r[0]
            for r in conn.execute("SELECT country FROM Dim_Country ORDER BY country").fetchall()
        ]
        rate_date = conn.execute(
            "SELECT rate_date FROM Dim_Currency WHERE currency_code = 'GBP'"
        ).fetchone()[0]

        return {
            "kpis": {
                "revenue": total_rev,
                "orders": orders_cnt,
                "customers": customers_cnt,
                "avg_check": avg_check,
                "line_items": int(kpi_row[3]),
            },
            "monthly": monthly,
            "top_products": top_products,
            "countries": countries,
            "loaded_files": loaded_files,
            "all_countries": all_countries,
            "rate_date": rate_date,
        }
    finally:
        conn.close()
