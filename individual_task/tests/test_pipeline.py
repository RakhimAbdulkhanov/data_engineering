import json

import pandas as pd

from pipeline.config import SCHEMA_SQL
from pipeline.dwh import load_period_to_dwh, query_dwh_analytics
from pipeline.fx_parquet import enrich_fx_and_store
from pipeline.incremental import update_incremental_customers, verify_incremental_vs_full
from pipeline.ingest_clean import clean_data, extract_period, skip_cleaning, validate_quality


def _write_sample_csv(path, rows):
    pd.DataFrame(rows).to_csv(path, index=False)


def test_branching_and_end_to_end_pipeline(tmp_path):
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    staging_dir = tmp_path / "staging"
    db_path = tmp_path / "warehouse" / "test_dwh.db"
    raw_dir.mkdir()

    # кладем тестові курси нбу в кеш шоб тест не залежав від мережі
    fake_nbu = [
        {"cc": "GBP", "rate": 58.0, "exchangedate": "07.12.2026"},
        {"cc": "USD", "rate": 45.0, "exchangedate": "07.12.2026"},
        {"cc": "EUR", "rate": 49.0, "exchangedate": "07.12.2026"},
    ]
    (raw_dir / "nbu_rates.json").write_text(json.dumps(fake_nbu), encoding="utf-8")

    # період 1 з брудними рядками -> має піти в clean_data
    p1_csv = raw_dir / "period_1_raw.csv"
    _write_sample_csv(
        p1_csv,
        [
            {
                "Unnamed: 0": "1", "InvoiceNo": "500001", "StockCode": "A1",
                "Description": "MUG", "Quantity": "2", "InvoiceDate": "01/10/2011 10:00",
                "UnitPrice": "5.00", "CustomerID": "1001.0", "Country": "United Kingdom",
            },
            {
                "Unnamed: 0": "2", "InvoiceNo": "C500002", "StockCode": "A1",
                "Description": "MUG", "Quantity": "-1", "InvoiceDate": "01/10/2011 10:05",
                "UnitPrice": "5.00", "CustomerID": "1001.0", "Country": "United Kingdom",
            },
            {
                "Unnamed: 0": "3", "InvoiceNo": "500003", "StockCode": "B2",
                "Description": "LAMP", "Quantity": "1", "InvoiceDate": "01/12/2011 11:00",
                "UnitPrice": "10.00", "CustomerID": "", "Country": "Germany",
            },
        ],
    )

    # період 2 чистий -> має піти в skip_cleaning
    p2_csv = raw_dir / "period_2_clean.csv"
    _write_sample_csv(
        p2_csv,
        [
            {
                "Unnamed: 0": "4", "InvoiceNo": "500010", "StockCode": "A1",
                "Description": "MUG", "Quantity": "3", "InvoiceDate": "05/10/2011 12:00",
                "UnitPrice": "5.00", "CustomerID": "1001.0", "Country": "United Kingdom",
            },
            {
                "Unnamed: 0": "5", "InvoiceNo": "500011", "StockCode": "B2",
                "Description": "LAMP", "Quantity": "1", "InvoiceDate": "05/15/2011 14:00",
                "UnitPrice": "20.00", "CustomerID": "1002.0", "Country": "France",
            },
        ],
    )

    # проганяєм період 1
    s1 = extract_period(1, p1_csv, staging_dir / "p1")
    s1 = validate_quality(s1)
    assert s1["branch"] == "clean_data"
    s1 = clean_data(s1)
    assert s1["cleaned_rows"] == 1 and s1["removed_rows"] == 2
    s1 = enrich_fx_and_store(s1, processed_dir=processed_dir, raw_dir=raw_dir, repeats=2)
    assert s1["roundtrip_max_error"] < 1e-12
    s1 = update_incremental_customers(s1, processed_dir=processed_dir)
    assert s1["incremental_stats"]["new_customers"] == 1
    s1 = load_period_to_dwh(s1, db_path=db_path, schema_sql=SCHEMA_SQL)
    assert s1["dwh_rows_loaded"] == 1

    # проганяєм період 2
    s2 = extract_period(2, p2_csv, staging_dir / "p2")
    s2 = validate_quality(s2)
    assert s2["branch"] == "skip_cleaning"
    s2 = skip_cleaning(s2)
    assert s2["cleaned_rows"] == 2 and s2["removed_rows"] == 0
    s2 = enrich_fx_and_store(s2, processed_dir=processed_dir, raw_dir=raw_dir, repeats=2)
    s2 = update_incremental_customers(s2, processed_dir=processed_dir)
    assert s2["incremental_stats"]["new_customers"] == 1
    assert s2["incremental_stats"]["updated_customers"] == 1
    s2 = load_period_to_dwh(s2, db_path=db_path, schema_sql=SCHEMA_SQL)
    assert s2["dwh_rows_loaded"] == 2

    # перевіряєм ідемпотентність
    replay = load_period_to_dwh(s2, db_path=db_path, schema_sql=SCHEMA_SQL)
    assert replay["dwh_already_loaded"] is True and replay["dwh_rows_loaded"] == 0

    # перевіряєм еквівалентність інкрементальної і повної обробки
    eq = verify_incremental_vs_full(processed_dir=processed_dir)
    assert eq["exact_match"] is True and eq["pence_diff"] == 0

    # перевіряєм sql аналітику dwh у gbp та uah
    gbp = query_dwh_analytics(db_path=db_path, max_period=2, currency="GBP")
    uah = query_dwh_analytics(db_path=db_path, max_period=2, currency="UAH")
    assert gbp["kpis"]["revenue"] == 45.0
    assert abs(uah["kpis"]["revenue"] - 45.0 * 58.0) < 1e-6
    assert gbp["kpis"]["customers"] == 2
