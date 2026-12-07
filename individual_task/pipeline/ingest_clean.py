import json
from decimal import Decimal, InvalidOperation
from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = [
    "Unnamed: 0",
    "InvoiceNo",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "UnitPrice",
    "CustomerID",
    "Country",
]


def _to_int(val):
    try:
        n = Decimal(str(val).strip())
    except InvalidOperation as err:
        raise ValueError(f"Invalid integer: {val}") from err
    if not n.is_finite() or n != n.to_integral_value():
        raise ValueError(f"Invalid integer: {val}")
    return int(n)


def _to_pence(val):
    try:
        n = Decimal(str(val).strip()) * 100
    except InvalidOperation as err:
        raise ValueError(f"Invalid price: {val}") from err
    if not n.is_finite() or n != n.to_integral_value():
        raise ValueError(f"Non-integral pence value: {val}")
    return int(n)


def _safe_int_pos(val):
    try:
        n = Decimal(str(val).strip())
        return n.is_finite() and n == n.to_integral_value() and int(n) > 0
    except InvalidOperation:
        return False


def _safe_price_pos(val):
    try:
        n = Decimal(str(val).strip()) * 100
        return n.is_finite() and n == n.to_integral_value() and int(n) > 0
    except InvalidOperation:
        return False


def _normalize_schema(df, period_id):
    # приводим очищений пакет до єдиної типізованої схеми з грошима у пенсах
    s = df.apply(lambda c: c.str.strip())
    out = pd.DataFrame(
        {
            "source_row_id": s["Unnamed: 0"].map(_to_int),
            "transaction_id": s["InvoiceNo"],
            "customer_id": s["CustomerID"].map(_to_int),
            "purchase_date": pd.to_datetime(s["InvoiceDate"], format="%m/%d/%Y %H:%M"),
            "product_id": s["StockCode"],
            "description": s["Description"],
            "quantity": s["Quantity"].map(_to_int),
            "price_pence": s["UnitPrice"].map(_to_pence),
            "country": s["Country"],
            "period_id": int(period_id),
        }
    )
    out["amount_pence"] = out["quantity"] * out["price_pence"]
    out = out.sort_values(["purchase_date", "source_row_id"]).reset_index(drop=True)
    return out


def extract_period(period_id, source_path, run_dir):
    run_path = Path(run_dir)
    run_path.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(source_path, dtype=str, keep_default_na=False)
    missing_cols = set(REQUIRED_COLUMNS) - set(raw.columns)
    if missing_cols:
        raise ValueError(f"Missing columns: {sorted(missing_cols)}")
    extracted_path = run_path / "extracted.csv"
    raw.to_csv(extracted_path, index=False)
    return {
        "period_id": int(period_id),
        "source_filename": Path(source_path).name,
        "run_dir": str(run_path),
        "path": str(extracted_path),
        "initial_rows": len(raw),
        "columns": len(raw.columns),
    }


def validate_quality(state):
    raw = pd.read_csv(state["path"], dtype=str, keep_default_na=False)
    if raw.empty:
        raise ValueError("Input batch is empty")
    s = raw.apply(lambda c: c.str.strip())

    # рахуєм проблемні рядки по кожному правилу якості
    issues = {
        "cancelled_invoice": int(s["InvoiceNo"].str.upper().str.startswith("C").sum()),
        "missing_customer": int((s["CustomerID"] == "").sum()),
        "missing_description": int((s["Description"] == "").sum()),
        "nonpositive_quantity": int((~s["Quantity"].map(_safe_int_pos)).sum()),
        "nonpositive_price": int((~s["UnitPrice"].map(_safe_price_pos)).sum()),
        "duplicate_row_id": int(s["Unnamed: 0"].duplicated().sum()),
    }
    total_issues = sum(issues.values())
    branch = "clean_data" if total_issues > 0 else "skip_cleaning"
    return {
        **state,
        "quality_issues": issues,
        "total_issues": total_issues,
        "branch": branch,
    }


def clean_data(state):
    raw = pd.read_csv(state["path"], dtype=str, keep_default_na=False)
    s = raw.apply(lambda c: c.str.strip())

    keep = ~s["InvoiceNo"].str.upper().str.startswith("C")
    keep &= s["CustomerID"] != ""
    keep &= s["Description"] != ""
    keep &= (s[["InvoiceNo", "StockCode", "Country", "InvoiceDate"]] != "").all(axis=1)
    keep &= s["Quantity"].map(_safe_int_pos)
    keep &= s["UnitPrice"].map(_safe_price_pos)
    keep &= s["CustomerID"].map(_safe_int_pos)

    cleaned_raw = s.loc[keep].drop_duplicates(subset=["Unnamed: 0"]).copy()
    normalized = _normalize_schema(cleaned_raw, state["period_id"])
    out_path = Path(state["run_dir"]) / "clean_batch.csv"
    normalized.to_csv(out_path, index=False)
    return {
        **state,
        "path": str(out_path),
        "cleaned_rows": len(normalized),
        "removed_rows": state["initial_rows"] - len(normalized),
        "branch_executed": "clean_data",
    }


def skip_cleaning(state):
    raw = pd.read_csv(state["path"], dtype=str, keep_default_na=False)
    normalized = _normalize_schema(raw, state["period_id"])
    out_path = Path(state["run_dir"]) / "clean_batch.csv"
    normalized.to_csv(out_path, index=False)
    return {
        **state,
        "path": str(out_path),
        "cleaned_rows": len(normalized),
        "removed_rows": 0,
        "branch_executed": "skip_cleaning",
    }
