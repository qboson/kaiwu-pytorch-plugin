"""An invalid forecast run must not replace a usable ETTh1 checkpoint."""

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch


def load(name):
    path = Path(__file__).resolve().parents[1] / "example/qdeq/simple" / (name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("stage", ["training", "gradient", "validation", "test"])
def test_bad_run_preserves_checkpoint(stage, monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "etth1_common", load("etth1_common"))
    entry = load("simple_train_example")
    path = tmp_path / "best.pt"
    torch.save({"epoch": 4}, path)
    monkeypatch.setattr(sys, "argv", ["train", "--epochs", "1", "--sampler", "anderson",
                                      "--checkpoint", str(path)])
    loaders = {"train": [(torch.ones(2, 1), torch.zeros(2, 1))], "val": "validation", "test": "test"}
    model = torch.nn.Linear(1, 1)
    model.deq = SimpleNamespace(get_last_stats=lambda: {"forward_nstep": 1, "backward_nstep": 1})
    before = [p.detach().clone() for p in model.parameters()]
    if stage == "training":
        model.register_forward_hook(lambda _m, _x, y: y * float("nan"))
    if stage == "gradient":
        model.weight.register_hook(lambda grad: torch.full_like(grad, float("inf")))
    monkeypatch.setattr(entry, "build_loaders", lambda path, **kwargs: loaders)
    monkeypatch.setattr(entry, "DEQForecaster", lambda *_: model)
    monkeypatch.setattr(entry, "evaluate", lambda _, split: {
        "mse": 0.5, "mae": float("nan") if split == stage else 0.2, "steps": 1
    })
    with torch.random.fork_rng(devices=[]), pytest.raises(FloatingPointError, match=stage):
        entry.main()
    assert torch.load(path, weights_only=True) == {"epoch": 4}
    if stage in ("training", "gradient"):
        for parameter, expected in zip(model.parameters(), before):
            torch.testing.assert_close(parameter, expected)
