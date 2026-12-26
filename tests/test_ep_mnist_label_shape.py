"""An EP digit prediction should be compared with exactly one target."""

import importlib.util
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset


@pytest.fixture
def entry(monkeypatch):
    """Use deterministic predictions without an MNIST download or SA solve."""
    pytest.importorskip("torchvision")
    path = Path(__file__).resolve().parents[1] / "example/ep_mnist/train_mnist.py"
    spec = importlib.util.spec_from_file_location("ep_mnist", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "SimulatedAnnealingOptimizer", lambda **kwargs: object())
    monkeypatch.setattr(module, "_readout", lambda model, states: states[:, 0])
    return module


class DigitModel(torch.nn.Module):
    """Take the first input column as the prediction and record the nudged targets."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(()))
        self.targets = []

    def equilibrate(self, inputs, sampler, targets=None, beta=None):
        if targets is not None:
            self.targets.append(targets)
        return inputs

    def objective(self, inputs, free, nudged, beta):
        return self.weight * 0


@pytest.mark.parametrize("column", [False, True])
def test_one_comparison_per_image(entry, column):
    predictions = torch.tensor([[3], [3], [8], [2]])
    labels = torch.tensor([3, 3, 8, 1])
    data = TensorDataset(predictions, labels[:, None] if column else labels)
    loader = DataLoader(data, batch_size=3)
    assert entry._accuracy(DigitModel(), {}, loader) == 0.75


def test_column_targets_still_have_ten_spins_per_image(entry):
    labels = torch.tensor([[3], [8], [3]])
    loader = DataLoader(TensorDataset(labels, labels), batch_size=2)
    model = DigitModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    entry._train_epoch(model, None, optimizer, loader, 1.0)
    torch.testing.assert_close(torch.cat(model.targets), entry._spin_targets(labels[:, 0]))


@pytest.mark.parametrize("training", [False, True])
def test_ambiguous_targets_are_rejected(entry, training):
    inputs = torch.tensor([[3], [8]])
    loader = DataLoader(TensorDataset(inputs, inputs.repeat(1, 2)), batch_size=2)
    model = DigitModel()
    with pytest.raises(ValueError, match="one digit"):
        if training:
            optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
            entry._train_epoch(model, None, optimizer, loader, 1.0)
        else:
            entry._accuracy(model, {}, loader)
