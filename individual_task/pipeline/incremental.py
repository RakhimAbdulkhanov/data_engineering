import json
from pathlib import Path

import pandas as pd

from pipeline.config import PROCESSED_DIR

STATE_COLS = [
    "customer_id",
    "orders_count",
    "items_qty",
    "total_spent_pence",
    "first_purchase_date",
    "last_purchase_date",
]


def _aggregate_customers(df):
    grouped = (
        df.groupby("customer_id", as_index=False)
        .agg(
            orders_count=("transaction_id", "nunique"),
            items_qty=("quantity", "sum"),
            total_spent_pence=("amount_pence", "sum"),
            first_purchase_date=("purchase_date", "min"),
            last_purchase_date=("purchase_date", "max"),
        )
        .sort_values("customer_id")
        .reset_index(drop=True)
    )
    return grouped[STATE_COLS]


def update_incremental_customers(state, processed_dir=PROCESSED_DIR):
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    period_id = int(state["period_id"])

    batch = pd.read_parquet(state["enriched_parquet"])
    incoming = _aggregate_customers(batch)

    state_file = processed_dir / "customers_state.parquet"
    log_file = processed_dir / "incremental_changes.json"

    # якщо період 1 або стану ще нема починаємо з порожньої таблиці
    if period_id == 1 or not state_file.exists():
        prev = pd.DataFrame(columns=STATE_COLS)
        changes_log = {}
    else:
        prev = pd.read_parquet(state_file)
        changes_log = json.loads(log_file.read_text(encoding="utf-8")) if log_file.exists() else {}

    prev_ids = set(prev["customer_id"].tolist())
    inc_ids = set(incoming["customer_id"].tolist())

    new_ids = inc_ids - prev_ids
    updated_ids = inc_ids & prev_ids
    unchanged_ids = prev_ids - inc_ids

    if prev.empty:
        merged = incoming.copy()
    else:
        combined = pd.concat([prev, incoming], ignore_index=True)
        merged = (
            combined.groupby("customer_id", as_index=False)
            .agg(
                orders_count=("orders_count", "sum"),
                items_qty=("items_qty", "sum"),
                total_spent_pence=("total_spent_pence", "sum"),
                first_purchase_date=("first_purchase_date", "min"),
                last_purchase_date=("last_purchase_date", "max"),
            )
            .sort_values("customer_id")
            .reset_index(drop=True)
        )
        merged = merged[STATE_COLS]

    merged.to_parquet(state_file, index=False, engine="pyarrow", compression="snappy")
    merged.to_parquet(
        processed_dir / f"customers_after_period_{period_id}.parquet",
        index=False,
        engine="pyarrow",
        compression="snappy",
    )

    period_stats = {
        "period_id": period_id,
        "batch_rows": len(batch),
        "batch_amount_pence": int(batch["amount_pence"].sum()),
        "new_customers": len(new_ids),
        "updated_customers": len(updated_ids),
        "unchanged_customers": len(unchanged_ids),
        "total_customers": len(merged),
        "cumulative_spent_pence": int(merged["total_spent_pence"].sum()),
    }
    changes_log[str(period_id)] = period_stats
    log_file.write_text(json.dumps(changes_log, indent=2), encoding="utf-8")

    return {
        **state,
        "customer_state_path": str(state_file),
        "incremental_stats": period_stats,
    }


def verify_incremental_vs_full(processed_dir=PROCESSED_DIR):
    # незалежно рахуємо повну агрегацію по всіх періодах і звіряєм з інкрементальним станом
    processed_dir = Path(processed_dir)
    period_files = sorted(processed_dir.glob("period_*_enriched.parquet"))
    if not period_files:
        raise FileNotFoundError("No enriched period parquet files found")

    full_df = pd.concat([pd.read_parquet(p) for p in period_files], ignore_index=True)
    full_customers = _aggregate_customers(full_df)
    inc_customers = pd.read_parquet(processed_dir / "customers_state.parquet")

    pd.testing.assert_frame_equal(
        inc_customers.reset_index(drop=True),
        full_customers.reset_index(drop=True),
        check_dtype=False,
    )

    total_inc_pence = int(inc_customers["total_spent_pence"].sum())
    total_full_pence = int(full_customers["total_spent_pence"].sum())
    result = {
        "periods_verified": len(period_files),
        "customers_incremental": len(inc_customers),
        "customers_full": len(full_customers),
        "pence_diff": total_inc_pence - total_full_pence,
        "exact_match": True,
    }
    (processed_dir / "incremental_verification.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    return result
