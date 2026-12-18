"""Encoder and decoder weight-only penalties should agree for the same layers."""

import importlib.util
from pathlib import Path

import pytest
import torch


@pytest.fixture(params=["BasicEncoder", "BasicDecoder"])
def network(request):
    path = Path(__file__).resolve().parents[1] / "example/qvae_mnist/model/networks.py"
    spec = importlib.util.spec_from_file_location("mnist_networks", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, request.param)


def test_penalty_does_not_overflow_half_reduction(network):
    model = network(node_sequence=[(256, 256)], weight_decay=0.125).half()
    layer = model._layers[0]
    with torch.no_grad():
        layer.weight.fill_(1)
        layer.bias.fill_(100)
    penalty = model.get_weight_decay()
    assert penalty.item() == 8192
    penalty.backward()
    torch.testing.assert_close(layer.weight.grad, torch.full_like(layer.weight, 0.25))
    assert layer.bias.grad is None
    model.weight_decay = 0
    assert model.get_weight_decay().item() == 0


@pytest.mark.parametrize("coefficient", [0., 0.1])
def test_empty_network_returns_scalar_zero(network, coefficient):
    value = network(node_sequence=[], weight_decay=coefficient).get_weight_decay()
    assert value.shape == () and value.item() == 0
