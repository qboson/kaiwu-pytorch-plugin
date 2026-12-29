"""Regression tests for cancellation in the EP input-layer gradient."""

import numpy as np
import pytest
import torch

from kaiwu.torch_plugin import EPConv2d, EPLinear, EquilibriumPropagation


class BothSpins:  # pylint: disable=too-few-public-methods
    """Enumerate both output spins with a positive gauge."""

    def solve(self, _matrix):
        """Return candidates for a one-spin model."""
        return np.array([[1, 1], [-1, 1]])


@pytest.mark.parametrize("conv", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_small_spin_flip_survives_batch_reduction(conv, reverse):
    """An unchanged sample must not erase another sample's Adam update."""
    layer = EPConv2d((1, 1, 1), 1, 1) if conv else EPLinear(1, 1)
    model = EquilibriumPropagation(layers=[layer])
    with torch.no_grad():
        layer.weight.fill_(2)
    inputs = torch.tensor([[1.0], [2.0**-26]])
    if reverse:
        inputs = inputs.flip(0)
    beta = 2.0**-16
    free = model.equilibrate(inputs, BothSpins())
    nudged = model.equilibrate(inputs, BothSpins(), -torch.ones_like(inputs), beta)
    assert torch.equal(free[0], torch.ones_like(inputs))
    assert torch.equal(nudged[0], torch.sign(inputs - beta))

    # Only the smaller input flips. Evaluate its two energies in Python
    # at fixed spins, independently of the model's energy and backward.
    def contrast(weight):
        field = weight * 2.0**-26
        return (field - (-field)) / (2 * beta)

    step = 0.125
    expected = (contrast(2 + step) - contrast(2 - step)) / (2 * step)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss = model.objective(inputs, free, nudged, beta)
    assert loss.item() == contrast(2)
    loss.backward()
    assert layer.weight.grad.item() == expected
    optimizer.step()
    assert layer.weight.item() == pytest.approx(2 - 0.01 * expected / (expected + 1e-8))


def test_multilayer_penalty_and_gradients_match_separate_energies():
    """Share only the clamped field and keep the solver states detached."""
    model = EquilibriumPropagation(layer_sizes=[1, 2, 2], output_penalty=0.75)
    inputs = torch.tensor([[0.5], [-0.25]], requires_grad=True)
    free = [torch.ones(2, 2, requires_grad=True) for _ in model.layers]
    nudged = [
        torch.tensor([[1.0, -1.0], [-1.0, 1.0]], requires_grad=True)
        for _ in model.layers
    ]
    reference = (model.energy(inputs, nudged) - model.energy(inputs, free)).mean() / 0.5
    params = [inputs, *model.parameters()]
    expected = torch.autograd.grad(reference, params)
    loss = model.objective(inputs, free, nudged, 0.5)
    assert torch.equal(loss, reference)
    loss.backward()
    for param, grad in zip(params, expected):
        torch.testing.assert_close(param.grad, grad)
    assert all(state.grad is None for state in free + nudged)


def test_overridden_energy_is_used_for_both_phases():
    """An energy override may add its own input-dependent interaction."""

    class ExtraInteraction(EquilibriumPropagation):
        """Add a quadratic interaction to the usual energy."""

        def energy(self, inputs, states):
            return super().energy(inputs, states) + (inputs.square() * states[0]).sum(-1)

    model = ExtraInteraction(layer_sizes=[1, 1])
    inputs = torch.tensor([[2.0]], requires_grad=True)
    free, nudged = [torch.ones_like(inputs)], [-torch.ones_like(inputs)]
    expected = model.energy(inputs, nudged) - model.energy(inputs, free)
    loss = model.objective(inputs, free, nudged, 1.0)
    assert loss.item() == expected.item()
    assert torch.equal(
        torch.autograd.grad(loss, inputs)[0], torch.autograd.grad(expected, inputs)[0]
    )


@pytest.mark.parametrize("dtype, beta", [(torch.float16, 2.0**-16), (torch.float32, 2.0**-128)])
def test_preserves_finite_phase_gradients(dtype, beta):
    """Combining two finite gradients before linear backward can overflow."""
    model = EquilibriumPropagation(layer_sizes=[1, 1], dtype=dtype)
    inputs = torch.tensor([[0.125], [0.0625]], dtype=dtype)
    spins = torch.tensor([[1.0], [-1.0]], dtype=dtype)
    model.objective(inputs, [spins], [-spins], beta).backward()
    assert model.layers[0].weight.grad.item() == 0.0625 / beta
    assert model.layers[0].bias.grad.item() == 0
