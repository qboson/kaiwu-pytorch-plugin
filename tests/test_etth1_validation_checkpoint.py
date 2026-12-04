"""Select ETTh1 checkpoint weights using validation before test evaluation."""

import importlib
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def cli(monkeypatch):
    pytest.importorskip("pandas", exc_type=ImportError)
    simple = Path(__file__).resolve().parents[1] / "example" / "qdeq" / "simple"
    monkeypatch.syspath_prepend(str(simple))
    modules = ("etth1_common", "simple_train_example")
    for name in modules:
        monkeypatch.delitem(sys.modules, name, raising=False)
    yield importlib.import_module("simple_train_example")
    for name in modules:
        sys.modules.pop(name, None)


class FakeForecaster(torch.nn.Module):
    def __init__(self, *args):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(1.0))
        self.deq = SimpleNamespace(
            get_last_stats=lambda: {"forward_nstep": 1, "backward_nstep": 1}
        )

    def forward(self, inputs):
        return inputs * self.scale


@pytest.mark.parametrize("mode, epoch", [("best-val", 2), ("last", 3)])
def test_saved_and_tested_weights_come_from_selected_epoch(cli, monkeypatch, tmp_path, mode, epoch):
    saved = tmp_path / "model.pt"
    checked = []
    val_mse = iter([4.0, 1.25, 2.0])
    loaded = {"train": [(torch.ones(2, 1), torch.zeros(2, 1))], "val": "val", "test": "test"}
    monkeypatch.setattr(cli, "build_loaders", lambda path: loaded)
    monkeypatch.setattr(cli, "DEQForecaster", FakeForecaster)

    def evaluate(model, loader):
        checked.append(model.scale.detach().clone())
        return {"mse": next(val_mse) if loader == "val" else 0.5, "mae": 0.1, "steps": 1}

    monkeypatch.setattr(cli, "evaluate", evaluate)
    monkeypatch.setattr(sys, "argv", [
        "train.py", "--epochs", "3", "--sampler", "anderson", "--checkpoint", str(saved),
        "--checkpoint-selection", mode,
    ])
    cli.main()
    checkpoint = torch.load(saved, weights_only=True)
    assert len(checked) == 4 and checkpoint["epoch"] == epoch
    assert checked[1] != checked[2]
    torch.testing.assert_close(checked[3], checked[epoch - 1])
    torch.testing.assert_close(checkpoint["state_dict"]["scale"], checked[3])
