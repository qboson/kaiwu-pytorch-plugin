"""Preserve small differences before converting scaled ETTh1 windows to float32."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def test_sensor_centering_precedes_float32_conversion(tmp_path, monkeypatch):
    path = Path(__file__).resolve().parents[1] / "example/qdeq/simple/etth1_common.py"
    spec = importlib.util.spec_from_file_location("etth1_common", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name in ("TRAIN_ROWS", "VAL_ROWS", "TEST_ROWS"):
        monkeypatch.setattr(module, name, 8)
    offset = 100_000_000
    values = offset + np.arange(24) % 2 + 3 * (np.arange(24) // 8)
    data = tmp_path / "series.csv"
    pd.DataFrame({"date": pd.date_range("2020-01-01", periods=24, freq="h"),
                  "OT": values}).to_csv(data, index=False)
    loaders = module.build_loaders(data, seq_len=2, pred_len=2, train_stride=1, eval_stride=1)
    scaled = (values - values[:8].mean()) / (values[:8].std() + 1e-8)
    for split, start in (("train", 0), ("val", 6), ("test", 14)):
        history, future = loaders[split].dataset[0]
        assert history.dtype == future.dtype == torch.float32
        torch.testing.assert_close(torch.cat((history, future))[:, 0],
                                   torch.tensor(scaled[start:start + 4], dtype=torch.float32))
