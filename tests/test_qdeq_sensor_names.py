"""A repeated ETTh1 sensor must not silently gain weight in forecast metrics."""

import importlib.util
from pathlib import Path

import pytest


@pytest.fixture
def loaders():
    """Run the actual loader against ten hourly readings."""
    pytest.importorskip("pandas")
    path = Path(__file__).resolve().parents[1] / "example/qdeq/simple/etth1_common.py"
    spec = importlib.util.spec_from_file_location("etth1_common", path)
    common = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(common)
    common.TRAIN_ROWS, common.VAL_ROWS, common.TEST_ROWS = 6, 2, 2
    return common.build_loaders


def _csv(tmp_path, header):
    data = tmp_path / "etth1.csv"
    rows = [f"{i},{i + 1},{10 - i}" for i in range(10)]
    data.write_text("\n".join([header, *rows]), encoding="utf-8-sig")
    return data


@pytest.mark.parametrize("header", ['date,OT,"OT"', 'date,"A,B","A,B"', "date,OT,date"])
def test_duplicate_columns_are_rejected(loaders, tmp_path, header):
    with pytest.raises(ValueError, match="duplicate"):
        loaders(_csv(tmp_path, header), seq_len=2, pred_len=1)


def test_literal_suffix_is_a_distinct_name(loaders, tmp_path):
    path = _csv(tmp_path, 'date,"A,B","A,B.1"')
    history, target = loaders(path, seq_len=2, pred_len=1)["val"].dataset[0]
    assert history.shape == (2, 2)
    assert target.shape == (1, 2)
