"""Exercise the MNIST two-optimizer loop with real QVAE losses and Adam."""

from copy import deepcopy
from dataclasses import dataclass
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from kaiwu.torch_plugin import BoltzmannMachine, QVAE


@dataclass
class Sampler:
    """Supply one spin row, with an optional failure on the BM update."""

    calls: int = 0
    failure: str | None = None

    def solve(self, matrix):
        """Distinguish the KL sample from the second, BM-only sample."""
        self.calls += 1
        if self.failure == "first":
            raise RuntimeError("first solve failed")
        if self.calls % 2 == 0:
            if self.failure == "raise":
                raise RuntimeError("second solve failed")
            if self.failure == "empty":
                return np.empty((0, len(matrix)))
        return np.ones((1, len(matrix)))


@pytest.fixture(name="training")
def training_case(monkeypatch):
    """Load just the tuner without importing optional plotting dependencies."""
    root = Path(__file__).resolve().parents[1] / "example/qvae_mnist"
    spec = importlib.util.spec_from_file_location("mnist_tuner", root / "trainer/model_tuner.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.syspath_prepend(str(root))
    with patch.dict(sys.modules):
        for name in ("utils", "utils.logging", "utils.exception"):
            sys.modules.pop(name, None)
        spec.loader.exec_module(module)
    config = SimpleNamespace(
        type="QVAE", num_latent_units=2, loss_type="mse",
        dist_beta=2.0, kl_beta=0.3, weight_decay=0.04,
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(1)
        model = QVAE(
            2, torch.nn.ReLU(), config, encoder=torch.nn.Linear(2, 2),
            decoder=torch.nn.Linear(2, 2), bm=BoltzmannMachine(2, device="cpu"),
            sampler=Sampler(),
        )
        vae = torch.optim.Adam([*model.encoder.parameters(), *model.decoder.parameters()], lr=0.01)
        bm = torch.optim.Adam(model.bm.parameters(), lr=0.01)
        tuner = module.ModelTuner(config)
        tuner.register_model(model)
        tuner.register_two_optimisers(vae, bm)
        data = TensorDataset(torch.eye(2), torch.arange(2))
        tuner.register_dataLoaders(DataLoader(data, batch_size=2), None)
        yield tuner, model, vae, bm


@pytest.mark.parametrize("failure", ["first", "raise", "empty", "gradient"])
def test_failed_batch_preserves_both_adam_states(training, failure):
    """A failed batch must not advance either optimizer or contaminate a retry."""
    tuner, model, vae, bm = training
    tuner.train(1)
    before = deepcopy((model.state_dict(), vae.state_dict(), bm.state_dict()))
    model.sampler.failure = failure
    handle = None
    if failure == "gradient":
        handle = model.bm.linear_bias.register_hook(lambda grad: torch.full_like(grad, torch.inf))
    solver_error = failure in ("first", "raise")
    error = RuntimeError if solver_error else FloatingPointError
    with pytest.raises(error, match="solve failed" if solver_error else "BM"):
        tuner.train(2)
    assert model.sampler.calls == (3 if failure == "first" else 4)
    torch.testing.assert_close(
        (model.state_dict(), vae.state_dict(), bm.state_dict()), before, rtol=0, atol=0
    )
    assert all(p.grad is None for p in model.parameters())
    if handle is not None:
        handle.remove()
    model.sampler.failure = None
    assert np.isfinite(tuner.train(2))
    for optimizer in (vae, bm):
        assert all(state["step"].item() == 2 for state in optimizer.state.values())


def test_success_matches_separate_updates(training):
    """Compare against the original successful update order with detached logits."""
    tuner, model, vae, bm = training
    reference, first, second = deepcopy((model, vae, bm))
    rng = torch.random.get_rng_state()
    actual = tuner.train(1)
    torch.random.set_rng_state(rng)
    inputs, _ = next(iter(tuner.train_loader))
    output, posterior, logits, _ = reference(inputs)
    loss = reference.loss(inputs, output, posterior)
    loss.backward()
    first.step()
    second.zero_grad()
    prior = reference.bm_loss(logits.detach(), 0.04)
    prior.backward()
    second.step()
    assert actual == pytest.approx((loss.item() + prior.item()) / len(inputs))
    torch.testing.assert_close(model.state_dict(), reference.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(vae.state_dict(), first.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(bm.state_dict(), second.state_dict(), rtol=0, atol=0)


def test_single_optimizer_still_uses_one_sample(training):
    """Single-stage training uses the VAE objective alone."""
    tuner, model, _, _ = training
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    tuner.register_optimiser(optimizer)
    assert np.isfinite(tuner.train(1))
    assert model.sampler.calls == 1
    assert optimizer.state[model.encoder.weight]["step"].item() == 1


@pytest.mark.parametrize("failure", ["loss", "gradient"])
def test_invalid_vae_phase_stops_before_second_solve(training, failure):
    """Do not request a second sample or create Adam state for a bad VAE update."""
    tuner, model, vae, bm = training
    if failure == "loss":
        invalid = TensorDataset(torch.full((1, 2), torch.nan), torch.zeros(1))
        tuner.train_loader = DataLoader(invalid)
    else:
        model.decoder.bias.register_hook(lambda grad: torch.full_like(grad, torch.inf))
    with pytest.raises(FloatingPointError, match=f"VAE {failure}"):
        tuner.train(1)
    assert model.sampler.calls == 1
    assert not vae.state and not bm.state
    assert all(p.grad is None for p in model.parameters())
