"""Invalid output fields must not count as MNIST classifications."""

import importlib.util
from pathlib import Path

import pytest
import torch


@pytest.fixture
def entry():
    """Load the example without downloading MNIST or starting a solver."""
    pytest.importorskip("torchvision")
    path = Path(__file__).resolve().parents[1] / "example/ep_mnist/train_mnist.py"
    spec = importlib.util.spec_from_file_location("ep_mnist", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Output(torch.nn.Module):
    """Use the supplied fields plus a real learned bias."""

    def __init__(self):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros(10))

    def drive(self, inputs):
        return inputs

    def bias_vector(self):
        return self.bias


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_invalid_field_in_one_sample_rejects_the_batch(entry, value):
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([Output()])
    fields = torch.zeros(2, 10)
    fields[1, 4] = value
    with pytest.raises(FloatingPointError, match="non-finite"):
        entry._readout(model, [fields, None])


def test_overflow_in_bias_addition_is_detected(entry):
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([Output()])
    limit = torch.finfo(torch.float32).max
    with torch.no_grad():
        model.layers[0].bias[0] = limit
    with pytest.raises(FloatingPointError, match="non-finite"):
        entry._readout(model, [torch.full((1, 10), limit), None])


def test_finite_bias_breaks_a_tie(entry):
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([Output()])
    with torch.no_grad():
        model.layers[0].bias[4] = 2
    fields = torch.zeros(2, 10)
    fields[1, 7] = 3
    assert entry._readout(model, [fields, None]).tolist() == [4, 7]
