"""Cell training must preserve checkpoints when saving a replacement fails."""

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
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


@torch.random.fork_rng(devices=[])
def test_periodic_save_failure_preserves_inference_and_allows_retry(
    trainer_module, monkeypatch, tmp_path
):
    torch.random.default_generator.manual_seed(42)
    args = SimpleNamespace(
        epochs=1, disable_tqdm=True, checkpoint_every=1, early_stopping_patience=0,
        latent_dim=2, num_visible=1, num_hidden=1, hidden_dim=4, normalization_method="layer",
        loss_type="mse", dist_beta=10.0, kl_beta=1e-5, representation="q",
        lr=0.01, rbm_lr=0.01, bm_weight_decay=0.0,
    )
    trainer = trainer_module.Trainer(args, torch.device("cpu"))
    sampler = SimpleNamespace(solve=lambda matrix: np.ones((1, len(matrix))))
    monkeypatch.setattr(trainer, "create_sampler", lambda: sampler)
    loader = [(torch.linspace(0, 1, 12).reshape(4, 3), torch.zeros(4, dtype=torch.long))]
    model, vae, bm = trainer.create_model(3, loader)
    best = tmp_path / "immune_kpp_qvae_best.pth"
    periodic = tmp_path / "model_epoch1.pth"

    def train():
        trainer.train(model, loader, loader, vae, bm, best)

    def check_inference(path, expected_q, expected_energy):
        restored, _, _ = trainer.create_model(3, loader, inference=True)
        restored.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        np.testing.assert_allclose(trainer.extract_representation(restored, loader), expected_q)
        np.testing.assert_allclose(trainer.compute_energy(restored, loader), expected_energy)

    train()
    original_q = trainer.extract_representation(model, loader)
    original_energy = trainer.compute_energy(model, loader)
    real_save = torch.save
    saves = 0

    def fail_periodic_save(state, destination):
        nonlocal saves
        real_save(state, destination)
        saves += 1
        if saves == 2:
            raise OSError("periodic save interrupted after serialization")

    with monkeypatch.context() as patcher:
        patcher.setattr(torch, "save", fail_periodic_save)
        with pytest.raises(OSError, match="periodic save interrupted"):
            train()

    updated_q = trainer.extract_representation(model, loader)
    assert not np.allclose(updated_q, original_q)
    check_inference(periodic, original_q, original_energy)
    check_inference(best, updated_q, trainer.compute_energy(model, loader))

    train()
    final_q = trainer.extract_representation(model, loader)
    final_energy = trainer.compute_energy(model, loader)
    assert not np.allclose(final_q, updated_q)
    for path in (best, periodic):
        check_inference(path, final_q, final_energy)
    assert set(tmp_path.iterdir()) == {best, periodic}
