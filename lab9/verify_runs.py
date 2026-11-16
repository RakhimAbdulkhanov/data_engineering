import json
from pathlib import Path
from time import monotonic, sleep

import pandas as pd
import requests

BASE = Path(__file__).resolve().parent
API = "http://127.0.0.1:8080/api/v2/dags/retail_branching_etl"


def execute():
    response = requests.patch(API, json={"is_paused": False}, timeout=20)
    response.raise_for_status()
    assert requests.get(API, timeout=20).json()["is_paused"] is False
    evidence = []
    for fixture in ["clean", "missing"]:
        run_id = f"lab9_{fixture}_verified_v2"
        endpoint = f"{API}/dagRuns/{run_id}"
        existing = requests.get(endpoint, timeout=20)
        if existing.status_code == 404:
            response = requests.post(f"{API}/dagRuns", json={
                "dag_run_id": run_id, "logical_date": None,
                "conf": {"fixture": fixture},
                "note": f"Lab 9 actual {fixture} input run",
            }, timeout=20)
            response.raise_for_status()
        elif existing.status_code != 200:
            existing.raise_for_status()
        deadline = monotonic() + 480
        while True:
            response = requests.get(endpoint, timeout=20)
            response.raise_for_status()
            run = response.json()
            if run["state"] in ["success", "failed"]:
                break
            if monotonic() > deadline:
                raise TimeoutError(f"Airflow run {run_id} still {run['state']}")
            sleep(3)
        response = requests.get(endpoint + "/taskInstances", timeout=20)
        response.raise_for_status()
        tasks = response.json()["task_instances"]
        states = {t["task_id"]: t["state"] for t in tasks}
        selected = "clean_data" if fixture == "missing" else "skip_cleaning"
        opposite = "skip_cleaning" if fixture == "missing" else "clean_data"
        assert run["state"] == "success", states
        assert states[selected] == "success", states
        assert states[opposite] == "skipped", states
        assert all(states[t] == "success" for t in [
            "extract", "validate", "choose_branch", "transform", "load", "report"])
        directory = BASE / "processed" / run_id
        summary = json.loads((directory / "summary.json").read_text("utf-8"))
        source = pd.read_csv(BASE / "task" / f"{fixture}.csv")
        expected = source.dropna() if fixture == "missing" else source.copy()
        expected = expected[expected.quantity > 1].copy()
        expected["discounted_amount_pence"] = (expected.amount_pence * 90 + 50) // 100
        expected = expected.sort_values(["amount_pence", "source_row_id"],
                                        ascending=[False, True]).reset_index(drop=True)
        output = pd.read_csv(directory / "output.csv")
        pd.testing.assert_frame_equal(expected, output, check_dtype=False)
        evidence.append({"fixture": fixture, "run_id": run_id,
                         "state": run["state"], "task_states": states,
                         "summary": summary, "independent_output_equal": True})
    (BASE / "processed/verification.json").write_text(
        json.dumps(evidence, indent=2), encoding="utf-8")
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    execute()
