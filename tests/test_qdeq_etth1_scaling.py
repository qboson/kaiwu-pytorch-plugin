"""Precision of the ETTh1 training statistics and forecast inputs."""

import runpy
from pathlib import Path

import numpy as np
import pytest
import torch


@pytest.fixture(scope="module")
def windows(tmp_path_factory):
    """Use the example's real split and CSV loader with two known signals."""
    pd = pytest.importorskip("pandas")
    root = Path(__file__).resolve().parents[1]
    example = runpy.run_path(str(root / "example/qdeq/simple/etth1_common.py"))
    train_rows = example["TRAIN_ROWS"]
    rows = train_rows + example["VAL_ROWS"] + example["TEST_ROWS"]
    offset = 100_000_000
    meter = offset + np.where(np.arange(rows) % 2 == 0, -1, 1)
    meter[train_rows:] = offset + 3
    frame = pd.DataFrame({
        "date": pd.date_range("2020-01-01", periods=rows, freq="h"),
        "steady": 19.73,
        "meter": meter,
    })
    path = tmp_path_factory.mktemp("etth1") / "series.csv"
    frame.to_csv(path, index=False)
    return example["build_loaders"](path, seq_len=2, pred_len=1)


def test_constant_channel_centers_on_zero(windows):
    """A constant decimal sensor reading has no deviation in any split."""
    for loader in windows.values():
        channel = loader.dataset.values[:, 0]
        assert torch.count_nonzero(channel) == 0


def test_forecast_windows_preserve_changes_on_top_of_a_large_offset(windows):
    """The training mean is the offset, with unit population deviation."""
    history, _ = windows["train"].dataset[0]
    _, target = windows["val"].dataset[0]
    torch.testing.assert_close(history[:, 1], torch.tensor([-1.0, 1.0]))
    torch.testing.assert_close(target[:, 1], torch.tensor([3.0]))
