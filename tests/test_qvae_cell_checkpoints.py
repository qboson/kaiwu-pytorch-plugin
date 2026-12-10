"""Cell training must preserve checkpoints when saving a replacement fails."""

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def trainer_module(monkeypatch):
    """Load the example without leaving its generic module names installed."""
    root = Path(__file__).resolve().parents[1] / "example/qvae_cell"
    spec = importlib.util.spec_from_file_location("cell_checkpoint_models", root / "models.py")
    models = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(models)
    with monkeypatch.context() as patcher:
        patcher.setitem(sys.modules, "models", models)
        spec = importlib.util.spec_from_file_location("cell_checkpoint_trainer", root / "trainer.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


def make_trainer(module, monkeypatch):
    """Keep the real training/checkpoint loop with deterministic epoch metrics."""
    args = SimpleNamespace(
        epochs=1, disable_tqdm=True, train_log_every=1,
        checkpoint_every=1, early_stopping_patience=0,
    )
    trainer = module.Trainer(args, torch.device("cpu"))
    metrics = {key: 0.5 for key in trainer.metric_keys}
    monkeypatch.setattr(trainer, "run_epoch", lambda *args: metrics.copy())
    return trainer


@pytest.mark.parametrize("checkpoint", ["best", "periodic"])
@pytest.mark.parametrize("failure", ["write", "replace"])
@pytest.mark.parametrize("existing", [True, False])
def test_failed_training_save_preserves_checkpoint(
    trainer_module, monkeypatch, tmp_path, checkpoint, failure, existing
):
    trainer = make_trainer(trainer_module, monkeypatch)
    best_path = tmp_path / "best.pth"
    target = best_path if checkpoint == "best" else tmp_path / "model_epoch1.pth"
    model = torch.nn.Linear(2, 1)
    if existing:
        torch.save(model.state_dict(), target)
        original = target.read_bytes()
    with torch.no_grad():
        model.weight.fill_(2.0)
    save_number = 1 if checkpoint == "best" else 2
    calls = 0

    if failure == "write":
        real_save = torch.save

        def interrupted_save(payload, destination):
            nonlocal calls
            calls += 1
            if calls == save_number:
                if hasattr(destination, "write"):
                    destination.write(b"partial checkpoint")
                else:
                    Path(destination).write_bytes(b"partial checkpoint")
                raise OSError("checkpoint write interrupted")
            return real_save(payload, destination)

        monkeypatch.setattr(trainer_module.torch, "save", interrupted_save)
    else:
        real_replace = trainer_module.os.replace

        def interrupted_replace(source, destination):
            nonlocal calls
            calls += 1
            if calls == save_number:
                raise OSError("checkpoint replacement interrupted")
            return real_replace(source, destination)

        monkeypatch.setattr(trainer_module.os, "replace", interrupted_replace)

    with pytest.raises(OSError, match="checkpoint .* interrupted"):
        trainer.train(model, None, None, None, None, best_path)

    if existing:
        assert target.read_bytes() == original
        assert "weight" in torch.load(target, weights_only=True)
    else:
        assert not target.exists()
    expected_files = {target.name} if existing else set()
    if checkpoint == "periodic":
        expected_files.add(best_path.name)
    assert {path.name for path in tmp_path.iterdir()} == expected_files


def test_training_replaces_both_checkpoints_with_loadable_state(
    trainer_module, monkeypatch, tmp_path
):
    trainer = make_trainer(trainer_module, monkeypatch)
    model = torch.nn.Linear(2, 1)
    paths = [tmp_path / "best.pth", tmp_path / "model_epoch1.pth"]
    for path in paths:
        torch.save({"obsolete": torch.tensor(0)}, path)

    history = trainer.train(model, None, None, None, None, paths[0])

    assert history["val_loss"] == [0.5]
    for path in paths:
        saved = torch.load(path, weights_only=True)
        assert saved.keys() == model.state_dict().keys()
        for key, value in model.state_dict().items():
            torch.testing.assert_close(saved[key], value)
    assert {path.name for path in tmp_path.iterdir()} == {path.name for path in paths}
