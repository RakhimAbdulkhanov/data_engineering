from pathlib import Path
import importlib.util
import sys
import pandas as pd
import pytest

PATH = Path(__file__).resolve().parents[1] / "main.py"


def module():
    assert PATH.exists(), "lab6 implementation missing"
    spec = importlib.util.spec_from_file_location("lab6_main", PATH)
    obj = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = obj
    spec.loader.exec_module(obj)
    return obj


def products():
    return pd.DataFrame([dict(product_url="https://example.test/1", name="book",
        category="Travel", price="10.00", currency="GBP",
        retrieved_at="2026-11-04T12:00:00+00:00")])


def rates():
    return [dict(cc=c, rate=r, exchangedate="04.11.2026")
            for c, r in [("GBP", 60), ("USD", 40), ("EUR", 50)]]


def test_currency_direction_roundtrip_and_duplicates():
    m = module()
    raw = pd.concat([products(), products()], ignore_index=True)
    out, checks = m.transform(raw, rates(), "20261104")
    assert len(out) == 1
    assert out.price_uah.iloc[0] == 600
    assert out.price_usd.iloc[0] == 15
    assert out.price_eur.iloc[0] == 12
    assert checks["duplicates_removed"] == 1


@pytest.mark.parametrize("change", ["duplicate_rate", "missing_rate", "wrong_date", "bad_price", "missing_name"])
def test_invalid_inputs_fail(change):
    m = module()
    p, r = products(), rates()
    if change == "duplicate_rate":
        r.append(r[0].copy())
    elif change == "missing_rate":
        r = r[1:]
    elif change == "wrong_date":
        r[0]["exchangedate"] = "05.11.2026"
    elif change == "bad_price":
        p.loc[0, "price"] = "not a price"
    else:
        p.loc[0, "name"] = None
    with pytest.raises(ValueError):
        m.transform(p, r, "20261104")


def test_file_roundtrip_and_three_analytics(tmp_path):
    m = module()
    out, _ = m.transform(products(), rates(), "20261104")
    comparison = m.store_compare(out, tmp_path, repeats=3)
    assert comparison["rows_equal"]
    assert set(comparison["formats"]) == {"CSV", "Parquet"}
    assert len(m.analytics(out)) == 3
