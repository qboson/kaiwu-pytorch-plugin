"""Class energy plots must follow the actual inference iteration."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


@pytest.fixture
def trainer_module(monkeypatch):
    pytest.importorskip("seaborn")
    root = Path(__file__).resolve().parents[1] / "example/qvae_mnist"
    # The trainer only needs the plotting functions for these tests.
    for name in ("model", "utils.loadMNIST", "utils.helpers", "utils.logging",
                 "utils.exception", "offline_mnist.model_tuner"):
        monkeypatch.setitem(sys.modules, name, Mock())
    spec = importlib.util.spec_from_file_location(
        "offline_mnist.trainer", root / "trainer/trainer.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class AlternatingLoader:
    passes = 0

    def __iter__(self):
        self.passes += 1
        order = [0, 1] if self.passes % 2 else [1, 0]
        for label in order:
            yield torch.tensor([[label + 0.25]]), torch.tensor([label])


@pytest.mark.parametrize("plot", [True, False])
def test_energy_class_alignment(trainer_module, tmp_path, plot):
    config = SimpleNamespace(type="QVAE", use_cuda=False, output_dir=tmp_path,
                             num_epochs=10, loss_type="mse")
    trainer = trainer_module.Trainer(config)
    trainer.test_loader = AlternatingLoader()
    trainer.tuner = Mock()
    trainer.tuner.train.return_value = 0.1
    trainer.tuner.test.return_value = (0.2, None, None, None)
    trainer.model = torch.nn.Linear(1, 1)
    trainer.model.energy = lambda x, loss: x[:, 0]
    for name in ("_setup_data", "_create_model", "_setup_tuner", "_save_energy_plot",
                 "_save_reconstruction", "_plot_training_curve"):
        setattr(trainer, name, Mock())
    trainer.train(compute_energy=plot)
    if plot:
        energies, labels = trainer._save_energy_plot.call_args.args
        assert energies == [label + 0.25 for label in labels]
    else:
        trainer._save_energy_plot.assert_not_called()
    assert trainer.test_loader.passes == int(plot)
    assert sorted(trainer.compute_energy(trainer.model, trainer.test_loader)) == [0.25, 1.25]
