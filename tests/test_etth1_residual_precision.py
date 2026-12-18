"""ETTh1 error reductions should not inherit low-precision overflow."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize("dtype, value", [
    (torch.float16, 32.0),
    (torch.float16, 40000.0),
    (torch.float32, 1e-25),
    (torch.float64, 0.125),
])
def test_evaluation_uses_wide_residuals(dtype, value):
    path = Path(__file__).resolve().parents[1] / "example/qdeq/simple/etth1_common.py"
    spec = importlib.util.spec_from_file_location("etth1_common", path)
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)

    model = torch.nn.Identity()
    model.deq = SimpleNamespace(get_last_stats=lambda: {"forward_nstep": 3})
    history = torch.full((3, 96, 1), value, dtype=dtype)
    target = torch.zeros_like(history)
    target[-1] = -history[-1]
    loader = [(history[:2], target[:2]), (history[2:], target[2:])]
    scores = example.evaluate(model, loader)

    v = history[0, 0, 0].item()
    assert scores["mse"] == pytest.approx(2 * v ** 2, abs=0)
    assert scores["mae"] == pytest.approx(4 * v / 3, abs=0)
    assert scores["steps"] == 3
