"""Avoid preparing ETTh1 windows that the trainer will never consume."""

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch


def load(name):
    path = Path(__file__).resolve().parents[1] / "example/qdeq/simple" / (name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_windows_keep_compact_index_and_values():
    common = load("etth1_common")
    data = np.arange(20000, dtype=np.float32).reshape(-1, 2)
    windows = common.ETTh1Windows(data, seq_len=4, pred_len=3, stride=2)
    starts = range(0, len(data) - 6, 2)
    assert len(windows) == len(starts)
    for index in (0, 1, -1):
        history, target = windows[index]
        start = starts[index]
        np.testing.assert_array_equal(history, data[start:start + 4])
        np.testing.assert_array_equal(target, data[start + 4:start + 7])
    assert sys.getsizeof(windows.starts) < 1024


def test_training_does_not_fetch_a_discarded_batch(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "etth1_common", load("etth1_common"))
    entry = load("simple_train_example")

    def batches():
        yield torch.ones(2, 1), torch.zeros(2, 1)
        raise AssertionError("read outside the one-batch budget")

    monkeypatch.setattr(sys, "argv", ["train", "--max-train-batches", "1", "--epochs", "1",
                                     "--sampler", "anderson", "--checkpoint", str(tmp_path / "c.pt")])
    loaders = {"train": batches(), "val": [], "test": []}
    monkeypatch.setattr(entry, "build_loaders", lambda path, **kwargs: loaders)
    model = torch.nn.Linear(1, 1)
    model.deq = SimpleNamespace(get_last_stats=lambda: {"forward_nstep": 1, "backward_nstep": 1})
    monkeypatch.setattr(entry, "DEQForecaster", lambda *args: model)
    monkeypatch.setattr(entry, "evaluate", lambda *args: {"mse": 1., "mae": 1., "steps": 1.})
    with torch.random.fork_rng(devices=[]):
        entry.main()
    assert (tmp_path / "c.pt").is_file()
