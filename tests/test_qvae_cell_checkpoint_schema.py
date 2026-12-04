"""Keep input identity checks compatible with ordinary PyTorch state dicts."""

import importlib
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def trainer_class(monkeypatch):
    pytest.importorskip("sklearn", exc_type=ImportError)
    folder = Path(__file__).resolve().parents[1] / "example" / "qvae_cell"
    monkeypatch.syspath_prepend(str(folder))
    for name in ("models", "trainer"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    yield importlib.import_module("trainer").Trainer
    for name in ("models", "trainer"):
        sys.modules.pop(name, None)


def configure(trainer, features, categories):
    pd = pytest.importorskip("pandas", exc_type=ImportError)
    obs = pd.DataFrame({"batch": pd.Categorical(["b1", "b2"], categories=categories, ordered=True)})
    trainer.batch_indices(SimpleNamespace(obs=obs), "batch")
    trainer.record_input_schema(features)


def test_training_checkpoints_preserve_schema_roundtrip(trainer_class, monkeypatch, tmp_path):
    args = SimpleNamespace(epochs=1, checkpoint_every=1, early_stopping_patience=0, disable_tqdm=True)
    trainer = trainer_class(args, "cpu")
    configure(trainer, ["g1", "g2"], ["b1", "b2"])
    model = torch.nn.Linear(2, 1)
    monkeypatch.setattr(trainer, "run_epoch", lambda *_args: dict.fromkeys(trainer.metric_keys, 0.0))
    best = tmp_path / "best.pth"
    trainer.train(model, None, None, None, None, best)

    for path in (best, tmp_path / "model_epoch1.pth"):
        checkpoint = torch.load(path, weights_only=True)
        trainer.validate_checkpoint_schema(checkpoint)
        restored = torch.nn.Linear(2, 1)
        restored.load_state_dict(checkpoint)
        torch.testing.assert_close(restored.weight, model.weight)
        configure(trainer, ["g2", "g1"], ["b1", "b2"])
        with pytest.raises(ValueError, match="feature names/order"):
            trainer.validate_checkpoint_schema(checkpoint)
        configure(trainer, ["g1", "g2"], ["b2", "b1"])
        with pytest.raises(ValueError, match="batch categories/order"):
            trainer.validate_checkpoint_schema(checkpoint)
        configure(trainer, ["g1", "g2"], ["b1", "b2"])

    trainer.validate_checkpoint_schema(dict(model.state_dict()))
