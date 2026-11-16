from pathlib import Path
import importlib.util
import sys

import pandas as pd
import pytest

PATH = Path(__file__).resolve().parents[1] / "tasks.py"


def module():
    assert PATH.exists(), "lab9 tasks missing"
    spec = importlib.util.spec_from_file_location("lab9_tasks", PATH)
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


def test_both_branches_and_new_calculation(tmp_path):
    m = module()
    df = pd.DataFrame({"source_row_id": [1,2,3], "quantity": [1,2,3],
                       "amount_pence": [100,255,995], "description": ["a","b","c"]})
    for dirty in [False, True]:
        source = tmp_path / f"input_{dirty}.csv"
        copy = df.copy()
        if dirty:
            copy.loc[1,"description"] = None
        copy.to_csv(source,index=False)
        state = m.extract(str(source), str(tmp_path / str(dirty)))
        check = m.validate(state)
        assert check["branch"] == ("clean_data" if dirty else "skip_cleaning")
        chosen = m.clean_data(check) if dirty else m.skip_cleaning(check)
        transformed = m.transform(chosen)
        loaded = m.load(transformed)
        result = m.report(loaded)
        out = pd.read_csv(result["output_path"])
        assert out.source_row_id.tolist() == ([3] if dirty else [3,2])
        assert out.discounted_amount_pence.tolist() == ([896] if dirty else [896,230])
        assert result["removed_rows"] == int(dirty)
        assert result["null_cells"] == int(dirty)
        assert result["initial_rows"] == 3
        assert result["transformed_rows"] == (1 if dirty else 2)


def test_empty_input_rejected(tmp_path):
    m = module()
    p = tmp_path / "empty.csv"
    pd.DataFrame(columns=["quantity", "amount_pence"]).to_csv(p,index=False)
    with pytest.raises(ValueError):
        m.validate(m.extract(str(p),str(tmp_path / "run")))
