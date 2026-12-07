import argparse
import json
import shutil
from pathlib import Path

from pipeline.config import (
    BATCH_FILES,
    DB_PATH,
    PROCESSED_DIR,
    RAW_DIR,
    STAGING_DIR,
    WAREHOUSE_DIR,
)
from pipeline.dwh import load_period_to_dwh, query_dwh_analytics
from pipeline.fx_parquet import enrich_fx_and_store, fetch_nbu_rates
from pipeline.incremental import update_incremental_customers, verify_incremental_vs_full
from pipeline.ingest_clean import clean_data, extract_period, skip_cleaning, validate_quality
from prepare_batches import prepare_batches


def run_single_period(period_id, reset_run_dir=True):
    source_path = RAW_DIR / BATCH_FILES[period_id]
    run_dir = STAGING_DIR / f"period_{period_id}"
    if reset_run_dir and run_dir.exists():
        shutil.rmtree(run_dir)

    # крок 1-2: extract та перевірка якості даних (лр 9)
    state = extract_period(period_id, source_path, run_dir)
    state = validate_quality(state)

    # крок 3: умовне розгалуження залежно від наявності помилок (лр 9)
    if state["branch"] == "clean_data":
        state = clean_data(state)
    else:
        state = skip_cleaning(state)

    # крок 4: збагачення курсами нбу та збереження csv/parquet (лр 6)
    state = enrich_fx_and_store(state, processed_dir=PROCESSED_DIR, raw_dir=RAW_DIR)

    # крок 5: інкрементальне оновлення клієнтів і трекінг змін (лр 7)
    state = update_incremental_customers(state, processed_dir=PROCESSED_DIR)

    # крок 6: завантаження у схему зірка sqlite dwh (лр 8)
    state = load_period_to_dwh(state, db_path=DB_PATH)
    return state


def run_full_pipeline(fresh=True, refresh_fx=False):
    if fresh:
        for folder in (STAGING_DIR, PROCESSED_DIR, WAREHOUSE_DIR):
            if folder.exists():
                shutil.rmtree(folder)

    prepare_batches()
    fx_info = fetch_nbu_rates(raw_dir=RAW_DIR, force_refresh=refresh_fx)

    runs = []
    for period_id in (1, 2, 3):
        result = run_single_period(period_id)
        runs.append(result)

    # тест ідемпотентності: повторне завантаження періоду 2 не має додавати дублікатів
    replay = load_period_to_dwh(runs[1], db_path=DB_PATH)
    assert replay["dwh_already_loaded"] is True and replay["dwh_rows_loaded"] == 0

    # перевірка інкрементальної обробки проти повної (лр 7)
    equivalence = verify_incremental_vs_full(PROCESSED_DIR)

    # підсумкова аналітика з dwh (лр 8)
    dwh_gbp = query_dwh_analytics(DB_PATH, max_period=3, currency="GBP")
    dwh_uah = query_dwh_analytics(DB_PATH, max_period=3, currency="UAH")

    audit = {
        "fx_info": fx_info,
        "periods": [
            {
                "period_id": r["period_id"],
                "source_filename": r["source_filename"],
                "initial_rows": r["initial_rows"],
                "total_issues": r["total_issues"],
                "quality_issues": r["quality_issues"],
                "branch_executed": r["branch_executed"],
                "cleaned_rows": r["cleaned_rows"],
                "removed_rows": r["removed_rows"],
                "roundtrip_max_error": r["roundtrip_max_error"],
                "storage_benchmark": r["storage_benchmark"],
                "incremental_stats": r["incremental_stats"],
                "dwh_rows_loaded": r["dwh_rows_loaded"],
                "dwh_counts": r["dwh_counts"],
            }
            for r in runs
        ],
        "idempotency_replay_period_2": {
            "already_loaded": replay["dwh_already_loaded"],
            "rows_loaded": replay["dwh_rows_loaded"],
            "fact_sales_total": replay["dwh_counts"]["Fact_Sales"],
        },
        "incremental_vs_full": equivalence,
        "final_kpis_gbp": dwh_gbp["kpis"],
        "final_kpis_uah": dwh_uah["kpis"],
    }

    audit_path = PROCESSED_DIR / "pipeline_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    return audit


def main():
    parser = argparse.ArgumentParser(description="Run full multi-currency retail pipeline")
    parser.add_argument("--refresh-fx", action="store_true", help="Force live NBU API refresh")
    args = parser.parse_args()

    audit = run_full_pipeline(fresh=True, refresh_fx=args.refresh_fx)
    print(f"NBU FX date: {audit['fx_info']['rate_date']} | GBP={audit['fx_info']['rates']['GBP']:.4f} UAH")
    for p in audit["periods"]:
        b = p["storage_benchmark"]
        inc = p["incremental_stats"]
        print(
            f"Period {p['period_id']} ({p['source_filename']}): "
            f"branch={p['branch_executed']}, rows {p['initial_rows']}->{p['cleaned_rows']}, "
            f"customers +{inc['new_customers']} new / {inc['updated_customers']} upd / {inc['unchanged_customers']} unch, "
            f"parquet {b['parquet_kb']}KB vs csv {b['csv_kb']}KB ({b['read_speedup_x']}x faster)"
        )
    eq = audit["incremental_vs_full"]
    print(
        f"Incremental == Full: {eq['exact_match']} "
        f"(customers={eq['customers_incremental']}, pence_diff={eq['pence_diff']})"
    )
    print(
        f"Idempotency replay Period 2: skipped={audit['idempotency_replay_period_2']['already_loaded']}, "
        f"Fact_Sales={audit['idempotency_replay_period_2']['fact_sales_total']}"
    )
    print(
        f"Final DWH Revenue: GBP {audit['final_kpis_gbp']['revenue']:,.2f} | "
        f"UAH {audit['final_kpis_uah']['revenue']:,.2f}"
    )


if __name__ == "__main__":
    main()
