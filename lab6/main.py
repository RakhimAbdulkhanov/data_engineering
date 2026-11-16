import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from urllib.parse import urljoin

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup

BASE = Path(__file__).resolve().parent
SITE = "https://books.toscrape.com/"
CATEGORIES = ("Travel", "Mystery", "Historical Fiction", "Science Fiction")


def extract(raw_dir, rate_date):
    # збираєм книги з чотирьох категорій і зберігаєм сирий html та csv
    raw_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    rows, sources = [], []
    retrieved = datetime.now(timezone.utc).isoformat()

    def soup(url):
        response = session.get(url, timeout=30)
        response.raise_for_status()
        response.encoding = "utf-8"
        name = f"page_{len(sources):03d}.html"
        (raw_dir / name).write_text(response.text, encoding="utf-8")
        sources.append({"url": url, "file": name})
        return BeautifulSoup(response.text, "html.parser")

    home = soup(SITE)
    links = {a.get_text(strip=True): urljoin(SITE, a["href"])
             for a in home.select(".side_categories ul ul a")}
    for category in CATEGORIES:
        url = links[category]
        while url:
            page = soup(url)
            for card in page.select("article.product_pod"):
                anchor = card.select_one("h3 a")
                price = card.select_one(".price_color").get_text(strip=True)
                if not price.startswith("£"):
                    raise ValueError(f"Unexpected currency: {price}")
                rows.append({
                    "product_url": urljoin(url, anchor["href"]),
                    "name": anchor["title"], "category": category,
                    "price": price.removeprefix("£"), "currency": "GBP",
                    "retrieved_at": retrieved,
                })
            next_link = page.select_one("li.next a")
            url = urljoin(url, next_link["href"]) if next_link else None
    products = pd.DataFrame(rows)
    products.to_csv(raw_dir / "products.csv", index=False)
    api = ("https://bank.gov.ua/NBUStatService/v1/statdirectory/"
           f"exchange?date={rate_date}&json")
    response = session.get(api, timeout=30)
    response.raise_for_status()
    rates = response.json()
    (raw_dir / "exchange_rates.json").write_text(
        json.dumps(rates, ensure_ascii=False, indent=2), encoding="utf-8")
    provenance = {"retrieved_at": retrieved, "rate_date": rate_date,
                  "api_url": api, "sources": sources,
                  "selection": list(CATEGORIES)}
    (raw_dir / "provenance.json").write_text(
        json.dumps(provenance, indent=2), encoding="utf-8")
    return products, rates


def transform(products, rates, rate_date):
    # перевіряєм ключові поля типи і прибираєм дублікати
    required = ["product_url", "name", "category", "price", "currency",
                "retrieved_at"]
    df = products.copy()
    if df.empty or df[required].isna().any().any():
        raise ValueError("Empty products or missing key field")
    if df[required].astype(str).apply(lambda s: s.str.strip().eq("")).any().any():
        raise ValueError("Blank key field")
    before = len(df)
    df = df.drop_duplicates("product_url").copy()
    df["price"] = pd.to_numeric(df["price"], errors="raise")
    df["retrieved_at"] = pd.to_datetime(df["retrieved_at"], utc=True)
    if not np.isfinite(df.price).all() or (df.price <= 0).any():
        raise ValueError("Invalid price")
    rf = pd.DataFrame(rates)
    rf = rf[rf.cc.isin(["GBP", "USD", "EUR"])].copy()
    expected = datetime.strptime(rate_date, "%Y%m%d").strftime("%d.%m.%Y")
    if (set(rf.cc) != {"GBP", "USD", "EUR"} or rf.cc.duplicated().any()
            or not rf.exchangedate.eq(expected).all()):
        raise ValueError("Missing, duplicated or wrong-date exchange rate")
    rf["exchangedate"] = pd.to_datetime(rf["exchangedate"], format="%d.%m.%Y")
    rf["rate"] = pd.to_numeric(rf["rate"], errors="raise")
    if not np.isfinite(rf.rate).all() or (rf.rate <= 0).any():
        raise ValueError("Invalid exchange rate")
    joined = df.merge(rf[["cc", "rate", "exchangedate"]],
                      left_on="currency", right_on="cc",
                      how="left", validate="many_to_one")
    if len(joined) != len(df) or joined.rate.isna().any():
        raise ValueError("Currency join changed rows or missed a rate")
    by_currency = rf.set_index("cc").rate
    # перераховуєм ціну з gbp у uah usd і eur
    joined["price_uah"] = joined.price * joined.rate
    joined["price_usd"] = joined.price_uah / by_currency["USD"]
    joined["price_eur"] = joined.price_uah / by_currency["EUR"]
    back_usd = joined.price_usd * by_currency["USD"] / joined.rate
    back_eur = joined.price_eur * by_currency["EUR"] / joined.rate
    np.testing.assert_allclose(back_usd, joined.price, rtol=1e-12)
    np.testing.assert_allclose(back_eur, joined.price, rtol=1e-12)
    max_err = float(max(np.max(abs(back_usd - joined.price)),
                        np.max(abs(back_eur - joined.price))))
    return joined, {"input_rows": before, "output_rows": len(joined),
                    "duplicates_removed": before - len(joined),
                    "roundtrip_max_error": max_err,
                    "rates": by_currency.to_dict(), "effective_date": expected}


def store_compare(df, processed, repeats=7):
    # записуєм csv і parquet і міряєм час повторного читання
    processed.mkdir(parents=True, exist_ok=True)
    csv = processed / "products_processed.csv"
    parquet = processed / "products_processed.parquet"
    df.to_csv(csv, index=False)
    df.to_parquet(parquet, index=False)
    formats, loaded = {}, {}
    for name, path, reader in [("CSV", csv, pd.read_csv),
                               ("Parquet", parquet, pd.read_parquet)]:
        reader(path)
        durations = []
        for _ in range(repeats):
            started = perf_counter()
            result = reader(path)
            durations.append((perf_counter() - started) * 1000)
        loaded[name] = result
        formats[name] = {"bytes": path.stat().st_size,
                         "read_ms_median": float(np.median(durations)),
                         "read_ms_samples": durations,
                         "dtypes": result.dtypes.astype(str).to_dict()}
    left = loaded["CSV"].copy()
    left["retrieved_at"] = pd.to_datetime(left.retrieved_at, utc=True)
    left["exchangedate"] = pd.to_datetime(left.exchangedate)
    pd.testing.assert_frame_equal(left, loaded["Parquet"], check_dtype=False,
                                  rtol=1e-12, atol=1e-12)
    return {"formats": formats, "rows_equal": True,
            "repeats": repeats, "rows": len(df)}


def analytics(df):
    # будуєм зведені таблиці по категоріях і цінових групах
    statistics = df.groupby("category").price_uah.agg(
        ["count", "mean", "median", "min", "max"]).reset_index()
    bands = pd.cut(df.price_uah, [0, 1000, 2000, 3000, np.inf],
                   labels=["0-1000", "1000-2000", "2000-3000", "3000+"])
    ranges = bands.value_counts(sort=False).rename_axis("range_uah").reset_index(
        name="count")
    shares = df.category.value_counts().rename_axis("category").reset_index(
        name="count")
    shares["share_percent"] = shares["count"] / len(df) * 100
    return {"category_statistics": statistics,
            "price_ranges": ranges, "category_shares": shares}


def make_figures(df):
    tables = analytics(df)
    stats = tables["category_statistics"]
    fig1, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(stats.category, stats["mean"], color="#4c78a8")
    ax.set(title="Average book price by category", xlabel="Category",
           ylabel="Mean price (UAH)")
    ax.tick_params(axis="x", rotation=12)
    fig1.tight_layout()
    fig2, ax = plt.subplots(figsize=(8, 4.5))
    ranges = tables["price_ranges"]
    ax.pie(ranges["count"], labels=ranges.range_uah, autopct="%1.1f%%")
    ax.set_title("Book counts by price range (UAH)")
    fig2.tight_layout()
    fig3, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(df.price_uah, bins=14, color="#59a14f", edgecolor="white")
    ax.set(title="Distribution of book prices", xlabel="Price (UAH)",
           ylabel="Number of books")
    fig3.tight_layout()
    return [fig1, fig2, fig3]


def run(offline=False, rate_date=None):
    rate_date = rate_date or datetime.now().strftime("%Y%m%d")
    raw, processed = BASE / "raw", BASE / "processed"
    if offline:
        products = pd.read_csv(raw / "products.csv")
        rates = json.loads((raw / "exchange_rates.json").read_text("utf-8"))
        rate_date = json.loads((raw / "provenance.json").read_text("utf-8"))["rate_date"]
    else:
        products, rates = extract(raw, rate_date)
    df, checks = transform(products, rates, rate_date)
    comparison = store_compare(df, processed)
    # читаєм підготовлений parquet із processed для аналітики
    processed_df = pd.read_parquet(processed / "products_processed.parquet")
    tables = analytics(processed_df)
    for name, table in tables.items():
        table.to_csv(processed / f"{name}.csv", index=False)
    summary = {"checks": checks, "comparison": comparison,
               "tables": {k: json.loads(v.to_json(orient="records"))
                          for k, v in tables.items()}}
    (processed / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"products: {len(processed_df)}; categories: {processed_df.category.nunique()}")
    print(f"rate effective date: {checks['effective_date']}")
    print(f"currency roundtrip max error: {checks['roundtrip_max_error']:.3g}")
    for name, record in comparison["formats"].items():
        print(f"{name}: {record['bytes']} bytes; median read {record['read_ms_median']:.4f} ms")
    for name, table in tables.items():
        print(name)
        print(table.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    return processed_df, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--no-show", action="store_true")
    parser.add_argument("--date")
    args = parser.parse_args()
    data, result = run(args.offline, args.date)
    if not args.no_show:
        make_figures(data)
        plt.show()
