import importlib.util
from pathlib import Path

import pendulum
from airflow.sdk import DAG, task

BASE = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("retail_tasks", BASE / "tasks.py")
functions = importlib.util.module_from_spec(spec)
spec.loader.exec_module(functions)

with DAG(
    dag_id="retail_branching_etl",
    start_date=pendulum.datetime(2026, 1, 1, tz="UTC"),
    schedule=None,
    catchup=False,
    params={"fixture": "clean"},
    tags=["lab9", "retail"],
) as dag:
    @task(task_id="extract")
    def extract_task(**context):
        fixture = (context["dag_run"].conf or {}).get("fixture", "clean")
        if fixture not in {"clean", "missing"}:
            raise ValueError("Unknown input fixture")
        run_id = context["run_id"].replace(":", "_").replace("/", "_")
        return functions.extract(
            str(BASE / "task" / f"{fixture}.csv"),
            str(BASE / "processed" / run_id),
        )

    @task(task_id="validate")
    def validate_task(state):
        return functions.validate(state)

    @task.branch(task_id="choose_branch")
    def branch_task(state):
        return state["branch"]

    @task(task_id="clean_data")
    def clean_task(state):
        return functions.clean_data(state)

    @task(task_id="skip_cleaning")
    def skip_task(state):
        return functions.skip_cleaning(state)

    @task(task_id="transform", trigger_rule="none_failed_min_one_success")
    def transform_task(**context):
        ti = context["ti"]
        selected = ti.xcom_pull(task_ids="validate")["branch"]
        state = ti.xcom_pull(task_ids=selected)
        return functions.transform(state)

    @task(task_id="load")
    def load_task(state):
        return functions.load(state)

    @task(task_id="report")
    def report_task(state):
        return functions.report(state)

    extracted = extract_task()
    validated = validate_task(extracted)
    branch = branch_task(validated)
    cleaned = clean_task(validated)
    unchanged = skip_task(validated)
    branch >> [cleaned, unchanged]
    transformed = transform_task()
    [cleaned, unchanged] >> transformed
    report_task(load_task(transformed))
