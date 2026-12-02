"""Regression tests for QDEQ ETTh1 split and window compatibility."""

# pylint: disable=import-outside-toplevel,redefined-outer-name

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("kaiwu")


@pytest.fixture(scope="module")
def common_module():
    """Load the example helper through the repository's local plugin source."""
    root = Path(__file__).resolve().parents[1]
    src_root = root / "src"
    sys.path.insert(0, str(src_root))
    import kaiwu

    kaiwu_src_path = str(src_root / "kaiwu")
    if kaiwu_src_path not in kaiwu.__path__:
        kaiwu.__path__ = [kaiwu_src_path, *kaiwu.__path__]
    path = root / "example/qdeq/simple/etth1_common.py"
    spec = importlib.util.spec_from_file_location("qdeq_etth1_window_budget", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def fake_etth1_data(common_module, monkeypatch, tmp_path):
    """Provide an offline data file and deterministic rows for all ETTh1 splits."""
    total_rows = common_module.TRAIN_ROWS + common_module.VAL_ROWS + common_module.TEST_ROWS
    frame = pd.DataFrame(
        {
            "date": np.arange(total_rows),
            "OT": np.linspace(0.0, 1.0, total_rows, dtype=np.float32),
        }
    )
    data_path = tmp_path / "ETTh1.csv"
    data_path.write_text("fixture", encoding="utf-8")
    monkeypatch.setattr(common_module.pd, "read_csv", lambda _path: frame.copy())
    return data_path


@pytest.mark.parametrize(
    ("seq_len", "pred_len", "split"),
    [
        (9000, 96, "training split"),
        (96, 2881, "evaluation split"),
    ],
)
def test_build_loaders_rejects_windows_that_exceed_splits(
    common_module, fake_etth1_data, seq_len, pred_len, split
):
    """Reject look-backs and horizons that leave one or more splits empty."""
    with pytest.raises(ValueError, match=split):
        common_module.build_loaders(
            fake_etth1_data, seq_len=seq_len, pred_len=pred_len
        )


def test_build_loaders_accepts_largest_valid_window_budget(common_module, fake_etth1_data):
    """The largest supported look-back and a normal horizon retain samples."""
    loaders = common_module.build_loaders(
        fake_etth1_data,
        seq_len=common_module.TRAIN_ROWS - 96,
        pred_len=96,
    )

    assert all(len(loader.dataset) > 0 for loader in loaders.values())
