"""Check the epoch coordinates saved by the MNIST trainer."""

import importlib
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest


def test_loss_curve_uses_logged_epoch_numbers(tmp_path, monkeypatch):
    """Match both curves to the one-based epochs in the training log."""
    for name in ("pandas", "matplotlib", "seaborn", "tqdm"):
        pytest.importorskip(name)
    root = Path(__file__).resolve().parents[1] / "example" / "qvae_mnist"
    monkeypatch.syspath_prepend(str(root))
    helpers = SimpleNamespace(plot_MNIST_output=None, t_SNE=None, create_tsne_animation=None)
    with patch.dict(sys.modules):
        for name in tuple(sys.modules):
            if name.split(".", 1)[0] in {"model", "trainer", "utils"}:
                del sys.modules[name]
        sys.modules["utils.helpers"] = helpers
        sys.modules["utils.loadMNIST"] = SimpleNamespace(loadMNIST=None)
        module = importlib.import_module("trainer.trainer")

    config = SimpleNamespace(type="QVAE", use_cuda=False, output_dir=str(tmp_path))
    trainer = module.Trainer(config)
    trainer.train_losses = [1.5, 1.0, 0.5]
    trainer.test_losses = [1.75, 1.25, 0.75]
    monkeypatch.setattr(module.plt, "show", lambda: None)
    try:
        trainer._plot_training_curve()
        lines = {line.get_label(): line for line in module.plt.gca().lines}
        for label, losses in (
            ("Training Loss", trainer.train_losses),
            ("Test Loss", trainer.test_losses),
        ):
            assert list(lines[label].get_xdata()) == [1, 2, 3]
            assert list(lines[label].get_ydata()) == losses
        assert (tmp_path / "qvae_training_curve.png").stat().st_size > 0
    finally:
        module.plt.close()
