"""Column alignment in the ETTh1 forecasting example."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def loaders():
    """Load the example directly, including when pytest runs in isolated mode."""
    pytest.importorskip("pandas")
    path = Path(__file__).resolve().parents[1] / "example/qdeq/simple/etth1_common.py"
    spec = importlib.util.spec_from_file_location("etth1_common", path)
    common = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(common)
    common.TRAIN_ROWS, common.VAL_ROWS, common.TEST_ROWS = 6, 2, 2
    return common.build_loaders


@pytest.mark.parametrize("extra", ["99", "88,99"])
def test_reject_unlabelled_readings(loaders, tmp_path, extra):
    path = tmp_path / "ETTh1.csv"
    rows = [f"{hour},{hour + 1},{extra}" for hour in range(10)]
    path.write_text("date,OT\n" + "\n".join(rows), encoding="utf-8")
    with pytest.raises(ValueError, match="header"):
        loaders(path, seq_len=2, pred_len=1)


def test_quoted_sensor_heading_keeps_the_ot_column(loaders, tmp_path):
    path = tmp_path / "ETTh1.csv"
    rows = [f"{hour},{10 - hour},{hour}" for hour in range(10)]
    path.write_text('date,"load,kW",OT\n' + "\n".join(rows), encoding="utf-8")
    val = loaders(path, seq_len=2, pred_len=1)["val"]
    _, target = val.dataset[0]
    assert target.shape == (1, 2)
    assert target[0, 1].item() == pytest.approx((6 - 2.5) / np.std(np.arange(6)))
