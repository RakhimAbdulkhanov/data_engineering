import sys
from pathlib import Path

import pendulum
from airflow.sdk import DAG, task

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from pipeline.config import BATCH_FILES, DB_PATH, PROCESSED_DIR, RAW_DIR, STAGING_DIR
from pipeline.dwh import load_period_to_dwh
from pipeline.fx_parquet import enrich_fx_and_store
from pipeline.incremental import update_incremental_customers, verify_incremental_vs_full
from pipeline.ingest_clean import clean_data, extract_period, skip_cleaning, validate_quality

with DAG(
    dag_id="retail_multicurrency_pipeline",
    start_date=pendulum.datetime(2026, 1, 1, tz="UTC"),
    schedule=None,
    catchup=False,
    params={"period_id": 1},
    tags=["individual_task", "etl", "dwh", "nbu_api"],
) as dag:

    @task(task_id="extract_period")
    def extract_task(**context):
        period_id = int((context["dag_run"].conf or {}).get("period_id", 1))
        if period_id not in BATCH_FILES:
            raise ValueError(f"Unsupported period_id: {period_id}")
        run_id = context["run_id"].replace(":", "_").replace("/", "_")
        source = RAW_DIR / BATCH_FILES[period_id]
        return extract_period(period_id, source, STAGING_DIR / run_id)

    @task(task_id="validate_quality")
    def validate_task(state):
        return validate_quality(state)

    @task.branch(task_id="choose_branch")
    def branch_task(state):
        return state["branch"]

    @task(task_id="clean_data")
    def clean_task(state):
        return clean_data(state)

    @task(task_id="skip_cleaning")
    def skip_task(state):
        return skip_cleaning(state)

    @task(task_id="enrich_fx_parquet", trigger_rule="none_failed_min_one_success")
    def enrich_task(**context):
        # берем гілку з validate_quality щоб уникнути порожнього xcom від branch
        ti = context["ti"]
        selected = ti.xcom_pull(task_ids="validate_quality")["branch"]
        state = ti.xcom_pull(task_ids=selected)
        return enrich_fx_and_store(state, processed_dir=PROCESSED_DIR, raw_dir=RAW_DIR)

    @task(task_id="update_incremental_state")
    def incremental_task(state):
        return update_incremental_customers(state, processed_dir=PROCESSED_DIR)

    @task(task_id="load_dwh_and_audit")
    def load_dwh_task(state):
        res = load_period_to_dwh(state, db_path=DB_PATH)
        if res["period_id"] == 3:
            res["incremental_vs_full"] = verify_incremental_vs_full(PROCESSED_DIR)
        return res

    extracted = extract_task()
    validated = validate_task(extracted)
    branch = branch_task(validated)
    cleaned = clean_task(validated)
    skipped = skip_task(validated)
    branch >> [cleaned, skipped]
    enriched = enrich_task()
    [cleaned, skipped] >> enriched
    load_dwh_task(incremental_task(enriched))
