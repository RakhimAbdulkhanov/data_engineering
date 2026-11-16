import json
from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parent


def prepare():
    source = BASE.parent / "lab7/processed/transactions_period_1.csv"
    df = pd.read_csv(source).head(200).copy()
    df["description"] = df["description"].astype(str)
    if df.isna().any().any():
        raise ValueError("Clean fixture already contains missing values")
    target = BASE / "task"
    target.mkdir(exist_ok=True)
    df.to_csv(target / "clean.csv", index=False)
    dirty = df.copy()
    dirty.loc[dirty.index[:3], "description"] = None
    dirty.loc[dirty.index[0], "country"] = None
    dirty.to_csv(target / "missing.csv", index=False)
    manifest = {"source": str(source.relative_to(BASE.parent)),
                "rows": len(df), "selection": "first 200 prepared rows",
                "injected_null_rows": dirty.index[:3].tolist(),
                "injected_null_cells": 4}
    (target / "fixtures.json").write_text(json.dumps(manifest, indent=2),
                                           encoding="utf-8")
    print(json.dumps(manifest))


if __name__ == "__main__":
    prepare()
