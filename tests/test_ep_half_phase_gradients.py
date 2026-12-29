"""Keep small EP updates when each phase has a large gradient."""

import numpy as np
import pytest
import torch

from kaiwu.torch_plugin import EPConv2d, EquilibriumPropagation


class IndependentPairs:
    """Solve each uncoupled hidden/output pair by checking all four states."""

    def __init__(self):
        self.calls = 0

    def assert_two_phases(self):
        """Neither backward nor objective should invoke the sampler again."""
        assert self.calls == 2

    def solve(self, matrix):
        """Return the unique maximum, flipping the gauge on the second call."""
        self.calls += 1
        sites = (len(matrix) - 1) // 2
        pairs = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]], dtype=np.int8)
        coupling = matrix[:sites, sites:-1]
        np.testing.assert_array_equal(coupling, np.diag(np.diag(coupling)))
        scores = pairs @ matrix[:-1, -1].reshape(2, sites)
        scores += (pairs[:, 0] * pairs[:, 1])[:, None] * np.diag(coupling)
        assert np.all((scores == scores.max(axis=0)).sum(axis=0) == 1)
        spins = pairs[scores.argmax(axis=0)].T.ravel()
        return np.append(spins, np.int8(1)) * (-1 if self.calls == 2 else 1)


@pytest.mark.parametrize("beta", [2.0**-8, 2.0**-9])
def test_hidden_convolution_phase_gradients_cancel_before_fp16_cast(beta):
    """Only one output changes. Both complete phase gradients overflow at beta=1/512."""
    layers = [EPConv2d((1, 16, 16), 1, 1, dtype=torch.float16) for _ in range(2)]
    model = EquilibriumPropagation(layers)
    with torch.no_grad():
        layers[0].weight.fill_(beta)
        layers[1].weight.fill_(beta / 2)
    inputs = torch.ones(1, 256, dtype=torch.float16)
    target = inputs.clone()
    target[0, -1] = -1
    sampler = IndependentPairs()
    free = model.equilibrate(inputs, sampler)
    nudged = model.equilibrate(inputs, sampler, target, beta)
    for state in [*free, nudged[0]]:
        torch.testing.assert_close(state, inputs)
    torch.testing.assert_close(nudged[1], target)

    optimizer = torch.optim.SGD(model.parameters(), lr=2.0**-12)
    loss = model.objective(inputs, free, nudged, beta)
    assert loss.item() == 1
    loss.backward()
    for layer, expected in zip(layers, (0, 2 / beta)):
        for parameter in layer.parameters():
            assert parameter.grad.item() == expected
    optimizer.step()
    sampler.assert_two_phases()
    assert layers[0].weight.item() == beta
    assert layers[1].weight.item() == beta / 2 - (2 / beta) * 2.0**-12


def test_unchanged_half_spins_have_zero_input_and_parameter_gradients():
    """A small positive beta should not corrupt an exact zero update."""
    model = EquilibriumPropagation(layer_sizes=(1, 1), dtype=torch.float16)
    inputs = torch.ones(1, 1, dtype=torch.float16, requires_grad=True)
    state = torch.ones_like(inputs, requires_grad=True)
    model.register_forward_hook(lambda *_: pytest.fail("objective calls energy directly"))
    loss = model.objective(inputs, [state], [state], beta=2.0**-16)
    assert loss.item() == 0
    loss.backward()
    assert state.grad is None
    for tensor in [inputs, *model.parameters()]:
        assert tensor.grad.item() == 0


def test_custom_energy_keeps_its_original_precision():
    """Custom objectives retain their existing dispatch and input dtypes."""
    class CustomEnergy(EquilibriumPropagation):
        """Energy that needs the original half inputs."""

        def energy(self, inputs, states):
            assert inputs.dtype == self.layers[0].weight.dtype == torch.float16
            return super().energy(inputs, states) * 2

    model = CustomEnergy(layer_sizes=(1, 1), dtype=torch.float16)
    inputs = torch.ones(1, 1, dtype=torch.float16)
    model.objective(inputs, [inputs], [-inputs], beta=2).backward()
    assert model.layers[0].bias.grad.item() == 2


def test_half_objective_does_not_publish_a_temporary_module():
    """Direct energy evaluation bypasses global module hooks and registration."""
    model = EquilibriumPropagation(layer_sizes=(1, 1), dtype=torch.float16)
    with torch.no_grad():
        model.layers[0].weight.fill_(0.25)
    x = torch.ones(1, 1, dtype=torch.float16)
    registrations = []
    registration = torch.nn.modules.module.register_module_module_registration_hook(
        lambda _, name, _child: registrations.append(name)
    )
    try:
        with torch.nn.modules.module.register_module_forward_hook(
            lambda *_: pytest.fail("objective invoked a global forward hook")
        ):
            loss = model.objective(x, [x], [-x], beta=0.5)
    finally:
        registration.remove()
    assert not registrations
    assert loss.item() == 1
    loss.backward()
    assert model.layers[0].weight.grad.item() == 4


@pytest.mark.parametrize("conv", [False, True])
def test_bfloat16_single_output_flip_keeps_both_updates(conv):
    """The 1,024 and 1,022 spin sums round to the same BF16 value."""
    if conv:
        layers = [EPConv2d((1, 32, 32), 1, 1, dtype=torch.bfloat16) for _ in range(2)]
        model = EquilibriumPropagation(layers)
        inputs = torch.ones(1, 1024, dtype=torch.bfloat16)
    else:
        model = EquilibriumPropagation(layer_sizes=(1, 1, 1), dtype=torch.bfloat16)
        inputs = torch.ones(1024, 1, dtype=torch.bfloat16)
    hidden, output = model.layers
    with torch.no_grad():
        hidden.weight.fill_(2)
        output.weight.fill_(1)

    # Each hidden field is 2, so the hidden spin stays positive even with
    # a negative neighbor. Nudging with beta 2 flips only the first output.
    target = inputs.clone()
    target[0, 0] = -1
    optimizer = torch.optim.SGD(model.parameters(), lr=0.25)
    loss = model.objective(inputs, [inputs, inputs], [inputs, target], beta=2)
    loss.backward()
    expected = 1 / inputs.shape[0]
    assert output.weight.grad.item() == expected
    assert output.bias.grad.item() == expected
    assert hidden.weight.grad.item() == hidden.bias.grad.item() == 0
    assert loss.item() == expected
    optimizer.step()
    assert output.bias.item() == -0.25 * expected


def test_balanced_bfloat16_correlations_stay_zero_after_promotion():
    """Two opposite hidden spins flip their outputs in a batch of twenty."""
    model = EquilibriumPropagation(layer_sizes=(1, 1, 1), dtype=torch.bfloat16)
    hidden, output = model.layers
    with torch.no_grad():
        hidden.weight.fill_(1)
        output.weight.fill_(0.5)
        output.bias.fill_(0.75)
    inputs = torch.tensor([[1.0]] * 3 + [[-1.0]] * 17, dtype=torch.bfloat16)
    inputs.requires_grad_()
    free = torch.ones_like(inputs)
    nudged = free.clone()
    nudged[[0, -1]] = -1
    loss = model.objective(inputs, [inputs, free], [inputs, nudged], beta=2)
    loss.backward()
    # Dividing before summing introduces a spurious update even in FP32.
    assert torch.count_nonzero(inputs.grad) == 0
    assert output.weight.grad.item() == 0
    assert output.bias.grad.item() == torch.tensor(0.1, dtype=torch.bfloat16).item()
