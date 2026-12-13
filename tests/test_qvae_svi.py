"""Offline parity between MNIST's legacy and opt-in SVI training loops."""

import importlib.util
from pathlib import Path
import sys
from types import ModuleType
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset


EXAMPLE = Path(__file__).resolve().parents[1] / "example" / "qvae_mnist"


def load_module(name, path):
    """Load just the training components without the visualization packages."""
    spec = importlib.util.spec_from_file_location(name, EXAMPLE / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def components(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    with patch.dict(sys.modules):
        for name, folder in [("utils", "utils"), ("svi_mnist", "model")]:
            package = ModuleType(name)
            package.__path__ = [str(EXAMPLE / folder)]
            sys.modules[name] = package
        for name in ("utils.exception", "utils.logging", "svi_mnist.networks"):
            sys.modules.pop(name, None)
        config = load_module("svi_config", "model/config.py").Config
        model = load_module("svi_mnist.model", "model/model.py").MnistQVAE
        tuner = load_module("svi_tuner", "trainer/model_tuner.py").ModelTuner
    return config, model, tuner


class OfflineSampler:
    """Return seeded spin rows and record each call to the solver."""

    def __init__(self):
        self.rng = np.random.default_rng(42)
        self.calls = 0

    def solve(self, matrix):
        self.calls += 1
        return self.rng.choice([-1, 1], size=(3, len(matrix)))


def run_training(components, loss_type, backend=None):
    config_type, model_type, tuner_type = components

    class OfflineModel(model_type):
        def _create_sampler(self, sampler_type):
            return OfflineSampler()

    options = {} if backend is None else {"backend": backend}
    config = config_type(num_latent_units=4, encoder_hidden_nodes=[6],
                         decoder_hidden_nodes=[6], loss_type=loss_type, **options)
    model = OfflineModel(8, torch.nn.ReLU(), config).cpu()
    x = torch.linspace(0.01, 0.99, 56).reshape(7, 8)
    model.set_dataset_mean(x.mean(0))
    model.set_train_bias(x.mean(0))
    data = DataLoader(TensorDataset(x, torch.zeros(len(x))), batch_size=3)
    tuner = tuner_type(config)
    tuner.register_model(model)
    tuner.register_dataLoaders(data, data)
    vae = torch.optim.Adam([*model.encoder.parameters(), *model.decoder.parameters()], lr=config.lr)
    bm = torch.optim.Adam(model.bm.parameters(), lr=config.bm_lr)
    tuner.register_two_optimisers(vae, bm)
    updates = []
    batch_losses = []
    for key in ("loss", "bm_loss"):
        original = getattr(model, key)

        def record_loss(*args, fn=original, **kwargs):
            value = fn(*args, **kwargs)
            batch_losses.append(value.item())
            return value

        setattr(model, key, record_loss)
    for optimizer in (vae, bm):
        optimizer.register_step_post_hook(
            lambda opt, args, kwargs: updates.append([p.detach().clone() for p in model.parameters()])
        )
    if backend == "svi":
        model.forward = Mock(side_effect=AssertionError("SVI must call the guide separately"))
        model.guide = Mock(wraps=model.guide)
        model.decode_latent = Mock(wraps=model.decode_latent)
        model.bm_loss = Mock(wraps=model.bm_loss)
    losses = [tuner.train(epoch) for epoch in range(2)]
    if backend == "svi":
        assert model.guide.call_count == model.decode_latent.call_count == 6
        assert model.bm_loss.call_count == 6
        assert all(not call.args[0].requires_grad for call in model.bm_loss.call_args_list)
    assert model.sampler.calls == len(updates) == len(batch_losses) == 12
    assert np.isfinite(batch_losses).all()
    return losses, batch_losses, updates, torch.get_rng_state()


@pytest.mark.parametrize("loss_type", ["bernoulli", "mse"])
def test_mnist_svi_matches_default_training(components, loss_type):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        reference = run_training(components, loss_type)
        torch.manual_seed(17)
        actual = run_training(components, loss_type, "svi")
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)


@pytest.mark.parametrize("backend", ["svi", "unsupported"])
def test_invalid_setup_fails_before_updating(components, backend):
    config_type, _, tuner_type = components
    tuner = tuner_type(config_type(backend=backend))
    with pytest.raises(ValueError):
        tuner.train(1)
