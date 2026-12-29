"""Regression tests for sharing an autocast scope across EP phases."""

import itertools
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from kaiwu.torch_plugin import EPConv2d, EPLinear, EquilibriumPropagation


def _enumerate_spins(matrix):
    """Enumerate the one or two spins in these tests, fixing the auxiliary spin."""
    rows = itertools.product((-1, 1), repeat=len(matrix) - 1)
    return np.array([(*row, 1) for row in rows], dtype=np.int8)


SAMPLER = SimpleNamespace(solve=_enumerate_spins)


@pytest.mark.parametrize("conv", [False, True])
@pytest.mark.parametrize("cache", [False, True])
def test_autocast_relaxation_preserves_objective_gradients(conv, cache):
    """One exact spin flip gives loss 1 and both parameter gradients -1."""
    layer = EPConv2d((1, 1, 1), 1, 1) if conv else EPLinear(1, 1)
    model = EquilibriumPropagation([layer])
    with torch.no_grad():
        layer.weight.fill_(-1)
    inputs = torch.ones(1, 1, requires_grad=True)
    target = torch.ones_like(inputs)
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=cache):
        free = model.equilibrate(inputs, SAMPLER)
        nudged = model.equilibrate(inputs, SAMPLER, target, beta=2)
        assert torch.is_autocast_cache_enabled() == cache
        assert torch.is_autocast_enabled("cpu")
        loss = model.objective(inputs, free, nudged, beta=2)

    torch.testing.assert_close(free[0], -target)
    torch.testing.assert_close(nudged[0], target)
    assert loss.item() == 1
    loss.backward()
    torch.testing.assert_close(layer.bias.grad, -torch.ones_like(layer.bias))
    torch.testing.assert_close(layer.weight.grad, -torch.ones_like(layer.weight))
    torch.testing.assert_close(inputs.grad, torch.ones_like(inputs))


def test_candidate_ranking_preserves_deeper_weight_gradient():
    """Ranking uses the second drive before a differentiable energy call."""
    model = EquilibriumPropagation(layer_sizes=(1, 1, 1))
    first, second = model.layers
    with torch.no_grad():
        first.weight.fill_(2)
        second.weight.fill_(-1)
    inputs = torch.ones(1, 1)
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=True):
        states = model.equilibrate(inputs, SAMPLER)
        energy = model(inputs, states)
    assert energy.item() == -3
    energy.backward()
    torch.testing.assert_close(second.weight.grad, torch.ones_like(second.weight))
    torch.testing.assert_close(first.weight.grad, -torch.ones_like(first.weight))


@pytest.mark.parametrize("conv", [False, True])
def test_no_grad_drive_keeps_autocast_precision_without_detaching_later_calls(conv):
    """An inference drive and a training drive can share an autocast region."""
    layer = EPConv2d((1, 1, 1), 1, 1) if conv else EPLinear(1, 1)
    inputs = torch.ones(1, 1)
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=True):
        with torch.no_grad():
            prediction = layer(inputs)
        output = layer(inputs)
    assert prediction.dtype == output.dtype == torch.bfloat16
    assert not prediction.requires_grad
    assert output.requires_grad
    output.sum().backward()
    torch.testing.assert_close(layer.weight.grad, torch.ones_like(layer.weight))


def test_no_grad_drive_retains_forward_mode_tangent():
    """Disabling reverse-mode recording should not detach input tangents."""
    layer = EPLinear(1, 1)
    inputs = torch.ones(1, 1)
    with torch.no_grad(), torch.autograd.forward_ad.dual_level():
        layer.weight.fill_(2)
        dual = torch.autograd.forward_ad.make_dual(inputs, torch.ones_like(inputs))
        result = torch.autograd.forward_ad.unpack_dual(layer.drive(dual))
        torch.testing.assert_close(result.tangent, 2 * inputs)


def test_no_grad_linear_accepts_sparse_input():
    """Sparse matrix multiplication works without creating a dense view."""
    layer = EPLinear(2, 1)
    inputs = torch.eye(2).to_sparse().requires_grad_()
    with torch.no_grad():
        torch.testing.assert_close(layer(inputs), layer.weight)
