import json
from decimal import Decimal, InvalidOperation
from pathlib import Path

import pandas as pd

from pipeline.config import BATCH_FILES, PERIOD_RANGES, RAW_DIR, SOURCE_CSV


def _is_valid_int(val):
    try:
        n = Decimal(str(val).strip())
        return n.is_finite() and n == n.to_integral_value()
    except InvalidOperation:
        return False


def _is_valid_price(val):
    try:
        n = Decimal(str(val).strip()) * 100
        return n.is_finite() and n == n.to_integral_value() and n > 0
    except InvalidOperation:
        return False


def _clean_mask(df):
    # залишаємо лише валідні додатні покупки з відомим покупцем
    s = df.apply(lambda col: col.str.strip())
    ok = ~s["InvoiceNo"].str.upper().str.startswith("C")
    ok &= s["CustomerID"] != ""
    ok &= s["Description"] != ""
    ok &= s["InvoiceNo"] != ""
    ok &= s["StockCode"] != ""
    ok &= s["Country"] != ""
    ok &= s["InvoiceDate"] != ""
    ok &= s["Quantity"].map(lambda v: _is_valid_int(v) and int(Decimal(v)) > 0)
    ok &= s["UnitPrice"].map(_is_valid_price)
    ok &= s["CustomerID"].map(lambda v: _is_valid_int(v) and int(Decimal(v)) > 0)
    return ok


def prepare_batches(source_csv=SOURCE_CSV, raw_dir=RAW_DIR):
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(source_csv, dtype=str, keep_default_na=False)
    dates = pd.to_datetime(df["InvoiceDate"].str.strip(), format="%m/%d/%Y %H:%M")

    manifest = {}
    for period_id, (start, end) in PERIOD_RANGES.items():
        mask = (dates >= start) & (dates < end)
        part = df.loc[mask].copy()
        filename = BATCH_FILES[period_id]
        if period_id == 2:
            # період 2 імітує вже попередньо очищену вигрузку для перевірки гілки skip_cleaning
            valid = _clean_mask(part)
            part = part.loc[valid].copy()
        out_path = raw_dir / filename
        part.to_csv(out_path, index=False)
        manifest[str(period_id)] = {
            "filename": filename,
            "start": start,
            "end": end,
            "rows": len(part),
            "precleaned": period_id == 2,
        }

    (raw_dir / "batches_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


if __name__ == "__main__":
    info = prepare_batches()
    print(json.dumps(info, indent=2, ensure_ascii=False))
