"""Check actual forecast entry-point backend selection with lightweight checkpoints."""

import importlib.util
from pathlib import Path
import sys
from types import ModuleType

import pytest
import torch


@pytest.mark.parametrize(("saved", "flags", "expected"), [
    ({"sampler": "anderson"}, [], "anderson"),
    ({"sampler": "anderson"}, ["--sampler", "cim"], "cim"),
    ({}, [], "sa"),
])
def test_forecast_restores_checkpoint_backend(monkeypatch, tmp_path, saved, flags, expected):
    inputs = torch.zeros(1, 8, 2)
    used = []

    class Forecaster:
        def __init__(self, *_args):
            pass

        def load_state_dict(self, state):
            torch.testing.assert_close(state["weight"], torch.arange(3))

        def __call__(self, history):
            return history

    common = ModuleType("etth1_common")
    common.DEFAULT_CHECKPOINT = tmp_path / "weights.pt"
    common.DEFAULT_DATA_PATH = tmp_path / "ETTh1.csv"
    common.build_loaders = lambda _: {"test": [(inputs, inputs)]}
    common.DEQForecaster = Forecaster
    common.build_config = object
    common.build_sampler = lambda name, seed: used.append((name, seed))
    common.evaluate = lambda *_: {"mse": 0., "mae": 0., "steps": 1}
    monkeypatch.setitem(sys.modules, common.__name__, common)
    torch.save({"state_dict": {"weight": torch.arange(3)}, **saved}, common.DEFAULT_CHECKPOINT)
    path = Path(__file__).resolve().parents[1] / "example/qdeq/simple/simple_forecast_example.py"
    spec = importlib.util.spec_from_file_location("etth1_forecast_sampler_entry", path)
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    monkeypatch.setattr(sys, "argv", ["forecast", "--seed", "9", *flags])

    entry.main()

    assert used == [(expected, 9)]
