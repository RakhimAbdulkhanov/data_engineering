import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import pandas as pd
import requests

from pipeline.config import CURRENCIES, NBU_API_URL, PROCESSED_DIR, RAW_DIR


def fetch_nbu_rates(raw_dir=RAW_DIR, force_refresh=False):
    # тягнем офіційні курси з api нбу і кешуєм у raw для відтворюваності
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    cache_file = raw_dir / "nbu_rates.json"

    if cache_file.exists() and not force_refresh:
        payload = json.loads(cache_file.read_text(encoding="utf-8"))
        source = "cache"
    else:
        resp = requests.get(NBU_API_URL, timeout=20)
        resp.raise_for_status()
        payload = resp.json()
        cache_file.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        source = "live_api"

    rates_df = pd.DataFrame(payload)
    rates_df = rates_df[rates_df["cc"].isin(CURRENCIES)].copy()
    if set(rates_df["cc"]) != set(CURRENCIES):
        raise ValueError("NBU response missing required currencies GBP/USD/EUR")

    rates = {row["cc"]: float(row["rate"]) for _, row in rates_df.iterrows()}
    rate_date = str(rates_df["exchangedate"].iloc[0])
    return {
        "rates": rates,
        "rate_date": rate_date,
        "source": source,
        "api_url": NBU_API_URL,
    }


def enrich_fx_and_store(state, processed_dir=PROCESSED_DIR, raw_dir=RAW_DIR, repeats=7):
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(
        state["path"],
        dtype={
            "source_row_id": "int64",
            "transaction_id": "str",
            "customer_id": "int64",
            "product_id": "str",
            "description": "str",
            "quantity": "int64",
            "price_pence": "int64",
            "country": "str",
            "period_id": "int64",
            "amount_pence": "int64",
        },
        parse_dates=["purchase_date"],
    )

    fx = fetch_nbu_rates(raw_dir=raw_dir)
    rates = fx["rates"]

    # рахуєм суми в чотирьох валютах на основі офіційних курсів нбу
    df["amount_gbp"] = df["amount_pence"] / 100.0
    df["amount_uah"] = df["amount_gbp"] * rates["GBP"]
    df["amount_usd"] = df["amount_uah"] / rates["USD"]
    df["amount_eur"] = df["amount_uah"] / rates["EUR"]

    # звіряєм зворотній перерахунок шоб не було помилки формули
    back_usd = df["amount_usd"] * rates["USD"] / rates["GBP"]
    back_eur = df["amount_eur"] * rates["EUR"] / rates["GBP"]
    np.testing.assert_allclose(back_usd, df["amount_gbp"], rtol=1e-12)
    np.testing.assert_allclose(back_eur, df["amount_gbp"], rtol=1e-12)
    roundtrip_err = float(
        max(np.max(np.abs(back_usd - df["amount_gbp"])), np.max(np.abs(back_eur - df["amount_gbp"])))
    )

    period_id = state["period_id"]
    csv_path = processed_dir / f"period_{period_id}_enriched.csv"
    parquet_path = processed_dir / f"period_{period_id}_enriched.parquet"
    df.to_csv(csv_path, index=False)
    df.to_parquet(parquet_path, index=False, engine="pyarrow", compression="snappy")

    # міряєм розмір і медіанний час читання csv проти parquet
    csv_times, parquet_times = [], []
    for _ in range(repeats):
        t0 = perf_counter()
        pd.read_csv(csv_path)
        csv_times.append((perf_counter() - t0) * 1000)

        t0 = perf_counter()
        pd.read_parquet(parquet_path)
        parquet_times.append((perf_counter() - t0) * 1000)

    csv_kb = round(csv_path.stat().st_size / 1024, 2)
    parquet_kb = round(parquet_path.stat().st_size / 1024, 2)
    csv_ms = round(median(csv_times), 2)
    parquet_ms = round(median(parquet_times), 2)

    benchmark = {
        "csv_kb": csv_kb,
        "parquet_kb": parquet_kb,
        "size_reduction_pct": round((1 - parquet_kb / csv_kb) * 100, 1),
        "csv_read_ms": csv_ms,
        "parquet_read_ms": parquet_ms,
        "read_speedup_x": round(csv_ms / parquet_ms, 2) if parquet_ms > 0 else 0.0,
    }

    return {
        **state,
        "enriched_parquet": str(parquet_path),
        "enriched_csv": str(csv_path),
        "fx_rates": rates,
        "fx_rate_date": fx["rate_date"],
        "roundtrip_max_error": roundtrip_err,
        "storage_benchmark": benchmark,
    }
