# Lab 9: real Airflow run

The DAG runs under Linux/WSL2, not native Windows Python.

Verified runtime: Apache Airflow 3.3.2, Python 3.12.16, pandas 3.0.5.

## Setup inside WSL Ubuntu

```bash
uv venv --python 3.12 ~/university-airflow/.venv
uv pip install --python ~/university-airflow/.venv/bin/python \
  'apache-airflow==3.3.2' pandas pytest \
  --constraint https://raw.githubusercontent.com/apache/airflow/constraints-3.3.2/constraints-3.12.txt
```

From the university root on Windows, first generate Lab 7 output and fixtures:

```powershell
python data_engineering/lab7/main.py
python data_engineering/lab9/prepare_fixtures.py
wsl -d Ubuntu -- bash /mnt/f/university/3yr-1/data_engineering/lab9/start_airflow.sh
```

Open http://127.0.0.1:8080. The startup script binds to loopback and enables
anonymous administrator access only for this local educational instance.
Do not expose this configuration to a network or use it in production.
Keep the foreground service running while executing the following command
from another terminal:

```powershell
python data_engineering/lab9/verify_runs.py
```

The verifier unpauses the actual DAG, submits the two fixture runs through
Airflow's REST API, waits for terminal state, reads back all task states,
and independently compares output CSV values. An existing run ID is inspected,
not blindly resubmitted. Fresh experiments should use new run IDs.

For Linux-side task and DAG regression tests:

```bash
~/university-airflow/.venv/bin/python -m pytest /mnt/f/university/3yr-1/data_engineering/lab9/tests -q
```

The first debug run `lab9_clean_verified` failed in Transform because a branch
task's return value was not stored as an ordinary XCom. The corrected DAG reads
the branch label from Validate. The report proves the two successful runs
`lab9_clean_verified_v2` and `lab9_missing_verified_v2`; it does not relabel
the failed debug run as successful.

Fixtures are deliberate tests built from the first 200 prepared Lab 7 rows:
`clean.csv` is unchanged; `missing.csv` has four blank cells in three known rows.
The output is run-specific under ignored `processed/`. Four null cells remove
three rows, not four. Transform retains quantity > 1, computes a 10% discounted
amount with integer half-up rounding to pence, and sorts descending by amount
with source identity as a tie-break.
