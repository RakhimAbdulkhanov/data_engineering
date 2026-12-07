import json
import shutil
from time import monotonic, sleep

import requests

from pipeline.config import DB_PATH, PROCESSED_DIR, RAW_DIR, STAGING_DIR, WAREHOUSE_DIR
from pipeline.dwh import load_period_to_dwh, query_dwh_analytics
from pipeline.fx_parquet import fetch_nbu_rates
from pipeline.incremental import verify_incremental_vs_full
from prepare_batches import prepare_batches

API = "http://127.0.0.1:8080/api/v2/dags/retail_multicurrency_pipeline"


def wait_for_dag_ready(timeout_sec=120):
    deadline = monotonic() + timeout_sec
    while monotonic() < deadline:
        try:
            r = requests.get(API, timeout=10)
            if r.status_code == 200:
                return
        except requests.RequestException:
            pass
        sleep(3)
    raise TimeoutError("Airflow DAG retail_multicurrency_pipeline not ready")


def execute_airflow_runs():
    # готуєм чистий стан перед реальним прогоном усіх трьох періодів в airflow
    for folder in (STAGING_DIR, PROCESSED_DIR, WAREHOUSE_DIR):
        if folder.exists():
            shutil.rmtree(folder)

    prepare_batches()
    fx_info = fetch_nbu_rates(raw_dir=RAW_DIR, force_refresh=False)

    wait_for_dag_ready()
    requests.patch(API, json={"is_paused": False}, timeout=20).raise_for_status()

    runs_evidence = []
    for period_id in (1, 2, 3):
        run_id = f"ind_period_{period_id}_run"
        endpoint = f"{API}/dagRuns/{run_id}"
        existing = requests.get(endpoint, timeout=20)
        if existing.status_code == 404:
            resp = requests.post(
                f"{API}/dagRuns",
                json={
                    "dag_run_id": run_id,
                    "logical_date": None,
                    "conf": {"period_id": period_id},
                    "note": f"Individual task Period {period_id}",
                },
                timeout=20,
            )
            resp.raise_for_status()

        deadline = monotonic() + 300
        while True:
            run = requests.get(endpoint, timeout=20).json()
            if run["state"] in ("success", "failed"):
                break
            if monotonic() > deadline:
                raise TimeoutError(f"Run {run_id} timed out in state {run['state']}")
            sleep(3)

        tasks = requests.get(f"{endpoint}/taskInstances", timeout=20).json()["task_instances"]
        states = {t["task_id"]: t["state"] for t in tasks}

        expected_branch = "skip_cleaning" if period_id == 2 else "clean_data"
        opposite_branch = "clean_data" if period_id == 2 else "skip_cleaning"
        assert run["state"] == "success", f"Period {period_id} failed: {states}"
        assert states[expected_branch] == "success", states
        assert states[opposite_branch] == "skipped", states

        # тягнем підсумковий xcom із фінального завдання load_dwh_and_audit
        xcom = requests.get(
            f"{endpoint}/taskInstances/load_dwh_and_audit/xcomEntries/return_value",
            timeout=20,
        )
        xcom.raise_for_status()
        payload = xcom.json()["value"]
        runs_evidence.append(
            {
                "period_id": period_id,
                "run_id": run_id,
                "dag_state": run["state"],
                "task_states": states,
                "result": payload,
            }
        )

    # тест ідемпотентності на періоді 2 після реального прогону airflow
    replay = load_period_to_dwh(runs_evidence[1]["result"], db_path=DB_PATH)
    assert replay["dwh_already_loaded"] is True and replay["dwh_rows_loaded"] == 0

    equivalence = verify_incremental_vs_full(PROCESSED_DIR)
    dwh_gbp = query_dwh_analytics(DB_PATH, max_period=3, currency="GBP")
    dwh_uah = query_dwh_analytics(DB_PATH, max_period=3, currency="UAH")

    audit = {
        "orchestrator": "Apache Airflow 3.3.2 (WSL Ubuntu)",
        "fx_info": fx_info,
        "periods": [
            {
                "period_id": e["result"]["period_id"],
                "run_id": e["run_id"],
                "source_filename": e["result"]["source_filename"],
                "initial_rows": e["result"]["initial_rows"],
                "total_issues": e["result"]["total_issues"],
                "quality_issues": e["result"]["quality_issues"],
                "branch_executed": e["result"]["branch_executed"],
                "cleaned_rows": e["result"]["cleaned_rows"],
                "removed_rows": e["result"]["removed_rows"],
                "roundtrip_max_error": e["result"]["roundtrip_max_error"],
                "storage_benchmark": e["result"]["storage_benchmark"],
                "incremental_stats": e["result"]["incremental_stats"],
                "dwh_rows_loaded": e["result"]["dwh_rows_loaded"],
                "dwh_counts": e["result"]["dwh_counts"],
                "airflow_task_states": e["task_states"],
            }
            for e in runs_evidence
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

    (PROCESSED_DIR / "pipeline_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    execute_airflow_runs()
