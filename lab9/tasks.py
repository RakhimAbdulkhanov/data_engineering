import json
from pathlib import Path

import pandas as pd


def extract(source, run_dir):
    output = Path(run_dir)
    output.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(source)
    path = output / "extracted.csv"
    df.to_csv(path, index=False)
    state = {"path": str(path), "run_dir": str(output),
             "initial_rows": len(df), "columns": len(df.columns)}
    print(json.dumps(state))
    return state


def validate(state):
    df = pd.read_csv(state["path"])
    if df.empty:
        raise ValueError("Input dataset is empty")
    null_cells = int(df.isna().sum().sum())
    return {**state, "null_cells": null_cells,
            "branch": "clean_data" if null_cells else "skip_cleaning"}


def clean_data(state):
    df = pd.read_csv(state["path"]).dropna()
    path = Path(state["run_dir"]) / "cleaned.csv"
    df.to_csv(path, index=False)
    return {**state, "path": str(path), "cleaned_rows": len(df),
            "removed_rows": state["initial_rows"] - len(df)}


def skip_cleaning(state):
    return {**state, "cleaned_rows": state["initial_rows"], "removed_rows": 0}


def transform(state):
    df = pd.read_csv(state["path"])
    df = df[df.quantity > 1].copy()
    # округлюєм знижку до пенса без похибок float
    df["discounted_amount_pence"] = (df.amount_pence * 90 + 50) // 100
    df = df.sort_values(["amount_pence", "source_row_id"],
                        ascending=[False, True])
    path = Path(state["run_dir"]) / "transformed.csv"
    df.to_csv(path, index=False)
    return {**state, "path": str(path), "transformed_rows": len(df)}


def load(state):
    df = pd.read_csv(state["path"])
    target = Path(state["run_dir"]) / "output.csv"
    df.to_csv(target, index=False)
    return {**state, "output_path": str(target)}


def report(state):
    result = {key: value for key, value in state.items() if key != "path"}
    target = Path(state["run_dir"]) / "summary.json"
    target.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return result
