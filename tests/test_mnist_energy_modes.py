"""CPU checks for evaluating MNIST energies during training."""

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


@pytest.fixture(name="trainer")
def trainer_fixture(monkeypatch, tmp_path):
    """Load the example trainer without model construction, data downloads or plotting."""
    path = Path(__file__).resolve().parents[1] / "example/qvae_mnist/trainer/trainer.py"
    for name in (
        "model", "energy_example.model_tuner", "utils.loadMNIST", "utils.helpers",
        "utils.logging", "utils.exception", "seaborn",
    ):
        monkeypatch.setitem(sys.modules, name, Mock())
    spec = importlib.util.spec_from_file_location("energy_example.trainer", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = SimpleNamespace(use_cuda=False, output_dir=tmp_path, loss_type="mse")
    return module.Trainer(config)


@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("fail", [False, True])
def test_energy_restores_individual_modes(trainer, training, fail):
    """An evaluation pass must not change subsequent dropout or batch norm behavior."""
    model = torch.nn.Sequential(torch.nn.Dropout(), torch.nn.BatchNorm1d(1))
    model.train(training)
    model[1].eval()
    data = [(torch.tensor([[1.0], [2.0]]), None)]

    def energy(inputs, loss_type):
        assert loss_type == "mse"
        assert not torch.is_grad_enabled()
        assert not any(module.training for module in model.modules())
        if fail:
            raise RuntimeError("energy unavailable")
        return inputs[:, 0]

    model.energy = energy
    if fail:
        with pytest.raises(RuntimeError, match="energy unavailable"):
            trainer.compute_energy(model, data)
    else:
        assert trainer.compute_energy(model, data) == [1.0, 2.0]

    assert model.training is training
    assert model[0].training is training
    assert not model[1].training
