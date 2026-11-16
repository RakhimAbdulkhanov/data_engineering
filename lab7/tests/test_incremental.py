import importlib.util
from pathlib import Path

import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]


def solution():
    path = ROOT / "main.py"
    assert path.exists(), "lab7/main.py is not implemented"
    spec = importlib.util.spec_from_file_location("lab7_solution", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_raw(path, rows):
    columns = ["Unnamed: 0", "InvoiceNo", "StockCode", "Description", "Quantity",
               "InvoiceDate", "UnitPrice", "CustomerID", "Country"]
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False)
    return path


def row(source=1, invoice="A1", customer="12345.0", date="12/1/2010 09:05",
        price="0.29", quantity="3", stock="POST", description=" postage "):
    return [source, invoice, stock, description, quantity, date, price, customer, "France"]


def test_preparation_preserves_equal_payloads_and_exact_money(tmp_path):
    lab = solution()
    path = write_raw(tmp_path / "raw.csv", [row(1), row(2)])
    data, stats = lab.prepare_transactions(path)
    assert list(data.source_row_id) == [1, 2]
    assert list(data.price_pence) == [29, 29]
    assert list(data.amount_pence) == [87, 87]
    assert list(data.customer_id) == [12345, 12345]
    assert list(data.product_id) == ["POST", "POST"]
    assert list(data.description) == ["postage", "postage"]
    assert data.purchase_date.iloc[0] == pd.Timestamp("2010-12-01 09:05")
    assert stats["raw"]["repeated_payload_extras"] == 1
    assert stats["retained"]["rows"] == 2


def test_preparation_exclusions_and_period_boundaries(tmp_path):
    lab = solution()
    rows = [row(1, date="3/31/2011 23:59"),
            row(2, invoice="A2", date="4/1/2011 00:00"),
            row(3, invoice="A3", date="8/1/2011 00:00"),
            row(4, invoice="C1", customer="", quantity="-1"),
            row(5, customer=""), row(6, description=""),
            row(7, quantity="0"), row(8, price="0")]
    data, stats = lab.prepare_transactions(write_raw(tmp_path / "raw.csv", rows))
    assert stats["exclusions"] == {"cancelled_invoice": 1, "missing_customer": 1,
                                   "missing_description": 1, "nonpositive_quantity": 1,
                                   "nonpositive_price": 1, "missing_key": 0}
    batches = lab.split_periods(data)
    assert [list(batch.source_row_id) for batch in batches] == [[1], [2], [3]]
    assert sum(stats["exclusions"].values()) + len(data) == stats["raw"]["rows"]


@pytest.mark.parametrize("changes", [
    {"customer": "12.5"}, {"date": "2011-01-01"}, {"price": "0.291"},
    {"quantity": "1.5"}, {"date": "12/10/2011 00:00"},
])
def test_invalid_source_values_rejected(tmp_path, changes):
    lab = solution()
    path = write_raw(tmp_path / "raw.csv", [row(**changes)])
    with pytest.raises(ValueError):
        data, _ = lab.prepare_transactions(path)
        lab.split_periods(data)


def test_empty_duplicate_identity_and_cross_period_invoice_rejected(tmp_path):
    lab = solution()
    for rows in ([], [row(1), row(1)],
                 [row(1), row(2, date="4/1/2011 00:00")]):
        with pytest.raises(ValueError):
            data, _ = lab.prepare_transactions(write_raw(tmp_path / "raw.csv", rows))
            lab.split_periods(data)


@pytest.mark.parametrize("customers, expected", [
    (["10001", "10002"], (1, 0, 2)),
    (["10001", "10001"], (0, 1, 1)),
    (["10001", "10001", "10002"], (1, 1, 2)),
])
def test_incremental_insert_update_uses_only_new_file(tmp_path, monkeypatch,
                                                      customers, expected):
    lab = solution()
    rows = [row(1, "A1", customers[0])]
    rows += [row(i, f"A{i}", customer, date="4/1/2011 11:15")
             for i, customer in enumerate(customers[1:], 2)]
    data, _ = lab.prepare_transactions(write_raw(tmp_path / "raw.csv", rows))
    batches = lab.split_periods(data)
    paths = [tmp_path / f"transactions_period_{i}.csv" for i in range(1, 4)]
    for batch, path in zip(batches, paths):
        batch.to_csv(path, index=False)
    state = tmp_path / "customers_current.csv"
    log = tmp_path / "processing.log"
    lab.process_batch(paths[0], state, 1, log)
    paths[0].unlink()
    read = pd.read_csv
    opened = []

    def record(path, *args, **kwargs):
        opened.append(Path(path).name)
        return read(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_csv", record)
    event = lab.process_batch(paths[1], state, 2, log)
    assert (event["new_customers"], event["updated_customers"],
            event["customers_after"]) == expected
    assert opened == [paths[1].name, state.name]
    result = lab.read_customers(state)
    assert result.total_spent_pence.sum() == 87 * len(rows)
    assert result.number_of_purchases.sum() == len(rows)
    assert result.last_purchase_date.max() == pd.Timestamp("2011-04-01 11:15")
    assert state.with_name("customers_period_2.csv").exists()


def test_full_run_reconciles_independent_source_reference(tmp_path):
    lab = solution()
    rows = [row(1, "A1", "10001"), row(2, "A1", "10001"),
            row(3, "A2", "10001", date="4/1/2011 11:15"),
            row(4, "A3", "10002", date="4/1/2011 12:15"),
            row(5, "A4", "10002", date="8/1/2011 21:30")]
    path = write_raw(tmp_path / "raw.csv", rows)
    summary = lab.run(path, tmp_path / "processed")
    assert summary["equality"]["all_fields"] is True
    assert summary["equality"]["source_id_multiplicities"] is True
    assert summary["totals"] == {"rows": 5, "invoices": 4, "customers": 2,
                                  "quantity": 15, "amount_pence": 435}
    assert [x["new_customers"] for x in summary["changes"]] == [1, 1, 0]
    full = lab.read_customers(tmp_path / "processed/customers_full.csv")
    assert list(full.number_of_purchases) == [2, 2]
    assert list(full.total_spent_pence) == [261, 174]
    assert summary["reference"]["method"] == "csv.DictReader + Decimal + invoice sets"
    assert (tmp_path / "processed/summary.json").exists()


def test_persisted_money_is_lossless_beyond_float_precision(tmp_path):
    lab = solution()
    path = write_raw(tmp_path / "raw.csv", [row(price="90071992547409.93", quantity="1")])
    data, _ = lab.prepare_transactions(path)
    data.to_csv(tmp_path / "transactions_period_1.csv", index=False)
    state = tmp_path / "customers_current.csv"
    lab.process_batch(tmp_path / "transactions_period_1.csv", state, 1, tmp_path / "processing.log")
    result = lab.read_customers(state)
    assert result.total_spent.iloc[0] == "90071992547409.93"
    assert result.total_spent_pence.iloc[0] == 9007199254740993


def test_third_stage_does_not_reopen_first_or_second_batch(tmp_path):
    lab = solution()
    rows = [row(1, "A1"), row(2, "A2", date="4/1/2011 10:00"),
            row(3, "A3", date="8/1/2011 22:05")]
    data, _ = lab.prepare_transactions(write_raw(tmp_path / "raw.csv", rows))
    state, log = tmp_path / "customers_current.csv", tmp_path / "processing.log"
    for period, part in enumerate(lab.split_periods(data), 1):
        path = tmp_path / f"transactions_period_{period}.csv"
        part.to_csv(path, index=False)
        lab.process_batch(path, state, period, log)
        path.unlink()
    result = lab.read_customers(state)
    assert result.number_of_purchases.iloc[0] == 3
    assert result.last_purchase_date.iloc[0] == pd.Timestamp("2011-08-01 22:05")


def test_source_identity_column_is_not_guessed(tmp_path):
    lab = solution()
    path = write_raw(tmp_path / "raw.csv", [row()])
    data = pd.read_csv(path, dtype=str)
    data.rename(columns={"Unnamed: 0": "unrelated_index"}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="source identity"):
        lab.prepare_transactions(path)
