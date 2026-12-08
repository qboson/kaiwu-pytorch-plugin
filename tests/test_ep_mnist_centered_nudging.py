"""Check the centered EP update against a one-layer analytic example."""

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from kaiwu.torch_plugin import EquilibriumPropagation


@pytest.fixture
def mnist_entry():
    pytest.importorskip("torchvision", exc_type=ImportError)
    path = Path(__file__).resolve().parents[1] / "example/ep_mnist/train_mnist.py"
    spec = importlib.util.spec_from_file_location("ep_mnist_centered_entry", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ExactFieldSampler:
    """Maximize the local fields of uncoupled output spins."""

    def __init__(self):
        self.fields = []

    def solve(self, matrix):
        fields = matrix[:-1, -1].copy()
        self.fields.append(fields)
        return np.array([np.append(np.where(fields < 0, -1, 1), 1)])


def test_centered_update_uses_both_nudges_and_no_free_solve(mnist_entry):
    model = EquilibriumPropagation(layer_sizes=(1, 10), dtype=torch.float64)
    with torch.no_grad():
        model.layers[0].weight.zero_()
    inputs = torch.tensor([[1.0], [2.0]], dtype=torch.float64)
    labels = torch.tensor([0, 3])
    targets = mnist_entry._spin_targets(labels).to(dtype=inputs.dtype)
    batches = DataLoader(TensorDataset(inputs, labels), batch_size=2)
    sampler = ExactFieldSampler()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.2)

    mnist_entry._train_epoch(model, sampler, optimizer, batches, 2.0, nudging="centered")

    np.testing.assert_array_equal(sampler.fields, torch.cat((-targets, targets)).numpy())
    expected = 0.2 * (inputs.T @ targets) / (len(inputs) * 2)
    torch.testing.assert_close(model.layers[0].weight, expected)


@pytest.mark.parametrize("flags,expected", [([], "one-sided"), (["--nudging", "centered"], "centered")])
def test_nudging_cli(mnist_entry, monkeypatch, flags, expected):
    monkeypatch.setattr(sys, "argv", ["train_mnist", *flags])
    assert mnist_entry._parse_args().nudging == expected
