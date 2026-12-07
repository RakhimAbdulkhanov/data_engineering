#!/usr/bin/env bash
set -eu
export PATH="$HOME/university-airflow/.venv/bin:/usr/local/bin:/usr/bin:/bin"
export AIRFLOW_HOME="$HOME/university-airflow/individual_home"
export AIRFLOW__CORE__DAGS_FOLDER="$(cd "$(dirname "$0")" && pwd)/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES=False
export AIRFLOW__CORE__SIMPLE_AUTH_MANAGER_ALL_ADMINS=True
export AIRFLOW__API__HOST=127.0.0.1
exec airflow standalone
