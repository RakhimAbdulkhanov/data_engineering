from pathlib import Path
import importlib.util
import sys
import pytest

pytest.importorskip("pendulum", reason="Airflow DAG regression test requires WSL environment with Airflow and pendulum")

PATH = Path(__file__).resolve().parents[1] / "dags/retail_branching_etl.py"


def test_convergence_reads_validation_not_branch_return():
    spec = importlib.util.spec_from_file_location("dag_regression", PATH)
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    calls = []
    class TaskInstance:
        def xcom_pull(self, task_ids=None):
            calls.append(task_ids)
            return {"validate": {"branch": "skip_cleaning"},
                    "skip_cleaning": {"path": "unused.csv"}}.get(task_ids)
    m.functions.transform = lambda value: value
    transform = m.dag.get_task("transform")
    assert transform.trigger_rule == "none_failed_min_one_success"
    assert transform.python_callable(ti=TaskInstance()) == {"path": "unused.csv"}
    assert calls == ["validate", "skip_cleaning"]
