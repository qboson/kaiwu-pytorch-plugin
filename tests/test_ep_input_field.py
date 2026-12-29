"""Check EP input fields before a solver commits to a spin."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from kaiwu.torch_plugin import EPLinear, EquilibriumPropagation


def both_spins():
    """Record submitted fields and offer both orientations of one spin."""
    fields = []

    def solve(matrix):
        fields.append(2 * matrix[0, 1])
        return np.array([[-1, 1], [1, 1]], dtype=np.int8)

    return SimpleNamespace(solve=solve, fields=fields)


@pytest.mark.parametrize("batch_size", [1, 3])
def test_first_field_and_update_do_not_depend_on_batch_partition(batch_size):
    """The same observed row should give a positive first field in either batch."""
    model = EquilibriumPropagation(layer_sizes=[6, 1])
    layer = model.layers[0]
    weights = torch.tensor([0.14, -0.06, 0.11, 0.27, 0.13, -0.34])
    with torch.no_grad():
        layer.weight.copy_(weights[:, None])
        layer.bias.fill_(-0.25)

    inputs = torch.zeros(3, 6)
    inputs[0].fill_(1)
    inputs[1, 0] = 0.5
    targets = torch.tensor([[-1.0], [1.0], [-1.0]])
    sampler = both_spins()
    groups = inputs.split(batch_size)
    free = torch.cat([model.equilibrate(x, sampler)[0] for x in groups])
    nudged = torch.cat([
        model.equilibrate(x, sampler, y, beta=1)[0]
        for x, y in zip(groups, targets.split(batch_size))
    ])

    # Summing all six *stored* FP32 weights in double leaves a positive gap.
    field = weights.double().sum().item() - 0.25
    assert field == 2**-28
    torch.testing.assert_close(free[:, 0], torch.tensor([1.0, -1.0, -1.0]))
    torch.testing.assert_close(nudged, targets)
    assert sampler.fields[0] == field
    assert 2 * model.ising_matrix(inputs[0])[0, 1] == field
    model.objective(inputs, [free], [nudged], beta=1).backward()
    # The first two rows contribute +2 and -1, the last contributes zero.
    assert layer.weight.grad[0, 0].item() == pytest.approx(1 / 3)
    assert layer.bias.grad.item() == pytest.approx(0, abs=1e-7)


@pytest.mark.parametrize("beta", [1.0, 2**-27])
def test_energy_and_objective_use_the_solver_input_field(beta):
    """A spin chosen by the solver must also minimize the reported free energy."""
    model = EquilibriumPropagation(layer_sizes=[6, 1])
    layer = model.layers[0]
    with torch.no_grad():
        layer.weight[:, 0].copy_(torch.tensor([0.14, -0.06, 0.11, 0.27, 0.13, -0.34]))
        layer.bias.fill_(-0.25)

    inputs = torch.ones(3, 6, requires_grad=True)
    positive = torch.ones(3, 1)
    sampler = both_spins()
    free = model.equilibrate(inputs, sampler)
    nudged = model.equilibrate(inputs, sampler, -positive, beta=beta)
    field = 2**-28
    torch.testing.assert_close(free[0], positive)
    torch.testing.assert_close(nudged[0], -positive)
    expected = torch.full((3,), -field)
    torch.testing.assert_close(model.energy(inputs, free), expected, rtol=0, atol=0)
    torch.testing.assert_close(model(inputs, nudged), -expected, rtol=0, atol=0)
    loss = model.objective(inputs, free, nudged, beta=beta)
    assert loss.dtype == torch.float32
    assert loss.item() == 2 * field / beta
    loss.backward()
    torch.testing.assert_close(layer.weight.grad, torch.full_like(layer.weight, 2 / beta))
    torch.testing.assert_close(layer.bias.grad, torch.full_like(layer.bias, 2 / beta))
    expected_grad = layer.weight.detach().T.expand_as(inputs) * (2 / beta / 3)
    torch.testing.assert_close(inputs.grad, expected_grad)


@pytest.mark.parametrize("custom", ["instance", "subclass"])
def test_custom_drive_is_still_used_for_solver_fields(custom):
    """A user-supplied drive takes precedence over the default matrix product."""

    class FixedDrive(EPLinear):
        """Drive that intentionally ignores its weights."""

        def drive(self, previous):
            return previous.new_full((previous.shape[0], 1), 3.0)

    layer = FixedDrive(2, 1)
    if custom == "instance":
        layer = EPLinear(2, 1)
        layer.drive = lambda x: x.new_full((x.shape[0], 1), 3.0)
    model = EquilibriumPropagation([layer])
    inputs = torch.zeros(2, 2)
    sampler = both_spins()
    states = model.equilibrate(inputs, sampler)
    torch.testing.assert_close(model.energy(inputs, states), torch.full((2,), -3.0))
    assert sampler.fields == [3.0, 3.0]
    assert model.ising_matrix(inputs[0])[0, 1] == 1.5
