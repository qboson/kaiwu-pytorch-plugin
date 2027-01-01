"""Check reconstruction curves with fixed batch losses and no solver or updates."""

import importlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


@pytest.fixture
def example(monkeypatch, tmp_path):
    """Load the trainer while keeping unrelated plotting and dataset helpers offline."""
    root = Path(__file__).resolve().parents[1] / "example/qvae_mnist"
    pytest.importorskip("seaborn", reason="install requirements/requirements_example.txt")
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(root))
    for key in list(sys.modules):
        if key.split(".")[0] in ("trainer", "utils", "model"):
            monkeypatch.delitem(sys.modules, key)
    monkeypatch.setitem(sys.modules, "utils.loadMNIST", SimpleNamespace(loadMNIST=None))
    monkeypatch.setitem(sys.modules, "utils.helpers", SimpleNamespace(
        plot_MNIST_output=None, t_SNE=None, create_tsne_animation=None,
    ))
    try:
        yield importlib.import_module("trainer.trainer")
    finally:
        for key in list(sys.modules):
            if key.split(".")[0] in ("trainer", "utils", "model"):
                sys.modules.pop(key)


class FixedLosses(torch.nn.Module):
    """Expose known per-image errors plus independent KL and BM contributions."""

    def __init__(self, omit_middle=False):
        super().__init__()
        self.omit_middle = omit_middle
        self.anchor = torch.nn.Parameter(torch.zeros(()))
        self.calls = 0

    def forward(self, data):
        """Count forward passes to catch extra calls for plotting."""
        self.calls += 1
        return data, None, data, None

    def loss(self, data, output, posterior):
        """Return the mean plus a fixed non-reconstruction term."""
        value = data.mean()
        self.last_recon_loss = value
        if self.omit_middle and self.calls % 3 == 2:
            del self.last_recon_loss
        return value + 2 + self.anchor

    def bm_loss(self, latent, weight_decay):
        """Contribute a fixed term to the training objective only."""
        return self.anchor - 20


@pytest.mark.parametrize("train_batch, test_batch, omit_middle", [
    (2, 3, False), (3, 2, False), (1, 1, True),
])
def test_distinguish_reconstruction_from_bm_training(example, train_batch, test_batch, omit_middle):
    """Uneven batches and two objective terms must leave identical reconstruction means."""
    config = SimpleNamespace(type="QVAE")
    tuner = example.ModelTuner(config)
    model = FixedLosses(omit_middle)
    tuner.register_model(model)
    tuner.register_two_optimisers(Mock(), Mock())
    dataset = torch.utils.data.TensorDataset(torch.tensor([[1.0], [1.0], [7.0]]), torch.arange(3))
    tuner.register_dataLoaders(
        example.DataLoader(dataset, train_batch), example.DataLoader(dataset, test_batch)
    )
    assert tuner.train(1) == pytest.approx(-15.0)
    assert tuner.test()[0] == pytest.approx(5.0)
    assert model.calls == (6 if omit_middle else 3)
    if omit_middle:
        assert tuner.last_train_recon_loss is None
        assert tuner.last_test_recon_loss is None
    else:
        assert tuner.last_train_recon_loss == pytest.approx(3.0)
        assert tuner.last_test_recon_loss == pytest.approx(3.0)


def test_render_and_export_reconstruction(example, monkeypatch, tmp_path):
    """Show separate reconstruction and objective curves and export the same values."""
    config = SimpleNamespace(type="QVAE", use_cuda=False, output_dir=str(tmp_path), num_epochs=10)
    trainer = example.Trainer(config)
    trainer.test_loader = [(None, torch.tensor([0]))]
    trainer.tuner = Mock()

    def fixed_epoch(epoch):
        trainer.tuner.last_train_recon_loss = 20 - epoch
        trainer.tuner.last_test_recon_loss = 20 + epoch
        return 2 - epoch

    trainer.tuner.train.side_effect = fixed_epoch
    trainer.tuner.test.side_effect = [(22 + i, None, None, None) for i in range(1, 11)]
    for method in ("_setup_data", "_create_model", "_setup_tuner", "_save_reconstruction"):
        monkeypatch.setattr(trainer, method, lambda *args: None)
    monkeypatch.setattr(example.plt, "show", lambda: None)
    _, train_losses, test_losses = trainer.train()
    figure = example.plt.gcf()
    try:
        assert len(figure.axes) == 2
        train, test = figure.axes[1].lines
        assert list(train.get_ydata()) == list(range(19, 9, -1))
        assert list(test.get_ydata()) == list(range(21, 31))
        assert (tmp_path / "qvae_training_curve.png").stat().st_size > 0
    finally:
        example.plt.close(figure)
    trainer.save_results()
    results = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    assert results["train_recon_losses"] == list(range(19, 9, -1))
    assert results["test_recon_losses"] == list(range(21, 31))
    assert results["train_losses"] == train_losses == list(range(1, -9, -1))
    assert results["test_losses"] == test_losses == list(range(23, 33))
