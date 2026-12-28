"""Offline QVAE training on small batches, including the real reconstruction plot."""

import importlib
from itertools import product
import logging
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch


class OfflineSampler:
    """Enumerate legal Ising states at the external solver boundary."""

    def __init__(self, **kwargs):
        self.calls = 0

    def solve(self, matrix):
        self.calls += 1
        spins = np.array(list(product((-1., 1.), repeat=len(matrix) - 1)))
        states = np.column_stack((spins, np.ones(len(spins))))
        energies = -np.einsum('bi,ij,bj->b', states, matrix, states)
        return states[np.argsort(energies)[:2]]


@pytest.fixture
def example(monkeypatch):
    """Keep the real trainer, model, and plotting helper. No downloads or FID."""
    import matplotlib.pyplot as plt

    folder = Path(__file__).resolve().parents[1] / "example" / "qvae_mnist"
    monkeypatch.syspath_prepend(str(folder))
    roots = {"model", "trainer", "utils"}
    previous = {k: v for k, v in sys.modules.items() if k.split(".")[0] in roots}
    for name in previous:
        del sys.modules[name]
    figures = set(plt.get_fignums())
    try:
        with monkeypatch.context() as deps:
            # These imports only serve the optional animation, FID and download paths.
            for name, module in {
                "gif": SimpleNamespace(frame=lambda fn: fn),
                "imageio": SimpleNamespace(),
                "torchvision": SimpleNamespace(transforms=None),
                "torchmetrics.image.fid": SimpleNamespace(FrechetInceptionDistance=None),
                "utils.loadMNIST": SimpleNamespace(loadMNIST=None),
                "utils.logging": SimpleNamespace(get_logger=logging.Logger),
            }.items():
                deps.setitem(sys.modules, name, module)
            trainer = importlib.import_module("trainer.trainer")
        monkeypatch.setattr(sys.modules["model.model"], "SimulatedAnnealingOptimizer", OfflineSampler)
        monkeypatch.setattr(plt, "show", lambda: None)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            yield trainer
    finally:
        for name in tuple(sys.modules):
            if name.split(".")[0] in roots:
                del sys.modules[name]
        sys.modules.update(previous)
        for figure in set(plt.get_fignums()) - figures:
            plt.close(figure)


def make_trainer(example, tmp_path, epochs, count):
    config = example.Config(
        num_epochs=epochs, batch_size=8, output_dir=str(tmp_path),
        encoder_hidden_nodes=[4], decoder_hidden_nodes=[4], num_latent_units=2,
        dist_beta=0.5, kl_beta=0.01,
    )
    config.use_cuda = False
    data = (np.linspace(0.05, 0.95, count * 784).reshape(count, 784), np.arange(count) % 2)
    return example.Trainer(config, data, data)


@pytest.mark.parametrize("epochs", [1, 9, 10, 21])
def test_reconstruction_schedule(example, tmp_path, monkeypatch, epochs):
    trainer = make_trainer(example, tmp_path, epochs, 8)
    save = Mock()
    monkeypatch.setattr(trainer, "_save_reconstruction", save)
    _, training, validation = trainer.train()

    assert len(training) == len(validation) == epochs
    assert np.isfinite(training).all() and np.isfinite(validation).all()
    expected = [*range(2, 21, 2), 21] if epochs == 21 else list(range(1, epochs + 1))
    assert [call.args[0] for call in save.call_args_list] == expected


@pytest.mark.parametrize("remainder", [1, 4])
def test_small_batch_plot_is_independent_of_schedule(example, tmp_path, remainder):
    trainer = make_trainer(example, tmp_path, 10, 8 + remainder)
    inputs = torch.linspace(0, 1, remainder * 784).reshape(remainder, 784)
    trainer._save_reconstruction(10, inputs, 1 - inputs)
    assert (tmp_path / "reconstruction_epoch_10.png").stat().st_size > 0


@pytest.mark.parametrize("remainder", [1, 4, 5, 7])
def test_short_run_plots_available_pairs_and_saves_weights(example, tmp_path, monkeypatch, remainder):
    import matplotlib.pyplot as plt

    trainer = make_trainer(example, tmp_path, 1, 8 + remainder)
    plot = example.plot_MNIST_output

    def capture(inputs, outputs, **kwargs):
        plot(inputs, outputs, **kwargs)
        assert len(inputs) == len(outputs) == remainder
        assert len(plt.gcf().axes) == 2 * min(5, remainder)

    monkeypatch.setattr(example, "plot_MNIST_output", capture)
    model, _, _ = trainer.train()

    assert (tmp_path / "reconstruction_epoch_1.png").stat().st_size > 0
    assert (tmp_path / "qvae_training_curve.png").stat().st_size > 0
    saved = torch.load(tmp_path / "model_final_QVAE.pt", weights_only=True)
    torch.testing.assert_close(saved, model.state_dict())
