"""Divergent epochs must not be treated as successful checkpoint runs."""

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def trainer(monkeypatch):
    root = Path(__file__).resolve().parents[1] / "example/qvae_cell"

    def load(name):
        spec = importlib.util.spec_from_file_location(name, root / (name + ".py"))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    monkeypatch.setitem(sys.modules, "models", load("models"))
    args = SimpleNamespace(epochs=2, disable_tqdm=True, checkpoint_every=1,
                           early_stopping_patience=0)
    return load("trainer").Trainer(args, torch.device("cpu"))


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize("split", ["train", "val"])
def test_bad_epoch_preserves_previous_best(trainer, tmp_path, split, bad):
    model = torch.nn.Linear(1, 1)
    checkpoint = tmp_path / "best.pth"
    scores = iter([1.0, 1.0, bad if split == "train" else 0.5, bad if split == "val" else 0.5])

    def run_epoch(*args):
        with torch.no_grad():
            model.weight.add_(1)
        return dict.fromkeys(trainer.metric_keys, next(scores))

    trainer.run_epoch = run_epoch
    with pytest.raises(FloatingPointError, match=f"{split} loss at epoch 2"):
        trainer.train(model, None, None, None, None, checkpoint)
    best = torch.load(checkpoint, weights_only=True)
    first = torch.load(tmp_path / "model_epoch1.pth", weights_only=True)
    torch.testing.assert_close(best["weight"], first["weight"])
    assert not (tmp_path / "model_epoch2.pth").exists()


def test_no_best_snapshot_is_not_success(trainer, tmp_path):
    checkpoint = tmp_path / "best.pth"
    trainer.run_epoch = lambda *args: dict.fromkeys(trainer.metric_keys, float("nan"))
    with pytest.raises(FloatingPointError, match="epoch 1"):
        trainer.train(torch.nn.Linear(1, 1), None, None, None, None, checkpoint)
    assert not list(tmp_path.iterdir())
