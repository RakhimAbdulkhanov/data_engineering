import csv
import importlib.util
from pathlib import Path
import sqlite3

import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]
COLUMNS = ["source_row_id", "transaction_id", "customer_id", "purchase_date",
           "product_id", "description", "quantity", "price_pence", "country", "amount_pence"]


def solution():
    path = ROOT / "main.py"
    assert path.exists(), "lab8/main.py is not implemented"
    spec = importlib.util.spec_from_file_location("lab8_solution", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sale(source, product="POST", description=" postage ", date="2010-12-01 09:05:00"):
    return [source, "0001", 12345, date, product, description, 3, 29, "France", 87]


def batch(path, rows):
    pd.DataFrame(rows, columns=COLUMNS).to_csv(path, index=False)
    return path


def test_load_preserves_valid_equal_facts_and_replay(tmp_path):
    lab = solution()
    source = batch(tmp_path / "period1.csv", [sale(1), sale(2)])
    labels = lab.canonical_products([source])
    assert labels == {"POST": "postage"}
    connection = lab.connect(tmp_path / "sales.db")
    assert lab.load_file(connection, source, labels) is True
    before = lab.snapshot(connection)
    assert before["counts"] == {"Dim_Date": 1, "Dim_Product": 1, "Dim_Country": 1,
                                 "Fact_Sales": 2, "Loaded_Files": 1}
    assert before["monthly"] == [{"year": 2010, "month": 12, "amount_pence": 174}]
    assert connection.execute("SELECT transaction_id FROM Fact_Sales").fetchall() == [
        ("0001",), ("0001",)]
    source.unlink()
    assert lab.load_file(connection, source, labels) is False
    assert lab.snapshot(connection) == before
    assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
    connection.close()


@pytest.mark.parametrize("failure", ["after_dimensions", "after_facts", "after_ledger"])
def test_injected_failure_rolls_back_every_table(tmp_path, failure):
    lab = solution()
    first = batch(tmp_path / "period1.csv", [sale(1)])
    second_sale = sale(2, "NEW", "new label", "2011-04-01 10:00:00")
    second_sale[8] = "Portugal"
    second = batch(tmp_path / "period2.csv", [second_sale])
    products = lab.canonical_products([first, second])
    connection = lab.connect(tmp_path / "sales.db")
    lab.load_file(connection, first, products)
    before = lab.snapshot(connection)
    with pytest.raises(RuntimeError, match="Injected failure"):
        lab.load_file(connection, second, products, fail_at=failure)
    assert lab.snapshot(connection) == before
    assert lab.load_file(connection, second, products) is True
    assert lab.snapshot(connection)["counts"]["Fact_Sales"] == 2
    connection.close()


def test_product_identity_and_latest_label_tiebreak(tmp_path):
    lab = solution()
    first = batch(tmp_path / "period1.csv", [sale(9, "A", "old"),
                                              sale(11, "B", "shared")])
    second = batch(tmp_path / "period2.csv", [sale(10, "A", " shared ")])
    products = lab.canonical_products([second, first])
    assert products == {"A": "shared", "B": "shared"}
    connection = lab.connect(tmp_path / "sales.db")
    lab.load_file(connection, first, products)
    lab.load_file(connection, second, products)
    assert connection.execute("SELECT * FROM Dim_Product ORDER BY product_id").fetchall() == [
        ("A", "shared"), ("B", "shared")]
    assert lab.analytics(connection)["description_totals"] == [
        {"description": "shared", "amount_pence": 261}]
    assert [row["product_id"] for row in lab.analytics(connection)["top3_products"]] == ["A", "B"]
    connection.close()


def test_missing_dimension_and_overlapping_source_id_fail(tmp_path):
    lab = solution()
    path = batch(tmp_path / "period1.csv", [sale(1)])
    overlap = batch(tmp_path / "period2.csv", [sale(1, "NEW", "new")])
    products = lab.canonical_products([path, overlap])
    connection = lab.connect(tmp_path / "sales.db")
    lab.load_file(connection, path, products)
    before = lab.snapshot(connection)
    with pytest.raises(sqlite3.IntegrityError):
        with connection:
            connection.execute("""INSERT INTO Fact_Sales VALUES
                (99, 'INV', '2010-12-01 09:05:00', '2010-12-01', 'MISSING',
                 'France', 3, 29, 87)""")
    with pytest.raises(sqlite3.IntegrityError):
        lab.load_file(connection, overlap, products)
    assert lab.snapshot(connection) == before
    connection.close()


def test_three_stage_run_has_independent_monthly_controls_and_safe_default(tmp_path):
    lab = solution()
    paths = [batch(tmp_path / f"period{i}.csv", [sale(
        i, date=date)]) for i, date in enumerate([
            "2010-12-01 09:05:00", "2011-04-01 10:00:00", "2011-08-01 21:30:00"], 1)]
    database, output = tmp_path / "sales.db", tmp_path / "output"
    summary = lab.run(paths, database, output, reset=True)
    assert [stage["after"]["counts"]["Fact_Sales"] for stage in summary["stages"]] == [1, 2, 3]
    assert [len(stage["after"]["monthly"]) for stage in summary["stages"]] == [1, 2, 3]
    assert all(summary["controls"]["equality"].values())
    assert summary["controls"]["source"]["amount_pence"] == 261
    assert summary["replay"]["unchanged"] is True
    assert summary["replay"]["before"] == summary["replay"]["after"]
    assert summary["rollback"]["injected_at"] == "after_ledger"
    assert summary["rollback"]["unchanged"] is True
    assert summary["rollback"]["before"] == summary["rollback"]["after"]
    again = lab.run(paths, database, tmp_path / "rerun")
    assert all(not stage["loaded"] for stage in again["stages"])
    assert summary["final"] == again["final"]
    assert len(summary["ledger"]) == 3
    assert (output / "summary.json").exists()


def test_fact_source_identity_is_mandatory(tmp_path):
    lab = solution()
    path = batch(tmp_path / "period1.csv", [sale(1)])
    products = lab.canonical_products([path])
    connection = lab.connect(tmp_path / "sales.db")
    lab.load_file(connection, path, products)
    before = lab.snapshot(connection)
    with pytest.raises(sqlite3.IntegrityError):
        with connection:
            connection.execute("""INSERT INTO Fact_Sales VALUES
                (NULL, 'INV', '2010-12-01 09:05:00', '2010-12-01', 'POST',
                 'France', 3, 29, 87)""")
    assert lab.snapshot(connection) == before
    connection.close()


def test_fractional_fact_integer_is_not_silently_truncated(tmp_path):
    lab = solution()
    invalid = sale(1)
    invalid[6], invalid[9] = "3.01", "87.29"
    path = batch(tmp_path / "period1.csv", [invalid])
    connection = lab.connect(tmp_path / "sales.db")
    before = lab.snapshot(connection)
    with pytest.raises((ValueError, TypeError)):
        lab.load_file(connection, path, {"POST": "postage"})
    assert lab.snapshot(connection) == before
    connection.close()


def test_label_reference_is_independent_and_chronological(tmp_path, monkeypatch):
    lab = solution()
    paths = [batch(tmp_path / f"period{i}.csv", [sale(source, "A", description, date)])
             for i, (source, description, date) in enumerate([
                 (99, "old", "2010-12-01 09:05:00"),
                 (1, "current", "2011-04-01 10:00:00"),
                 (100, "   ", "2011-08-01 21:30:00")], 1)]
    assert lab.canonical_products(paths) == {"A": "current"}
    monkeypatch.setattr(lab, "canonical_products", lambda files: {"A": "wrong"})
    with pytest.raises(AssertionError, match="Independent product labels"):
        lab.run(paths, tmp_path / "sales.db", tmp_path / "output")
