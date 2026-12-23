"""Check contrastive gradients against empirical binary distributions."""

import pytest
import torch

from kaiwu.torch_plugin.bm.full_boltzmann_machine import BoltzmannMachine
from kaiwu.torch_plugin.bm.restricted_boltzmann_machine import RestrictedBoltzmannMachine


@pytest.fixture(name="model", params=["full", "restricted"])
def binary_model(request):
    """Use exact binary fractions to separate reduction error from initialization."""
    if request.param == "full":
        machine = BoltzmannMachine(4, device="cpu")
    else:
        machine = RestrictedBoltzmannMachine(2, 2, device="cpu")
    with torch.no_grad():
        machine.linear_bias.copy_(torch.tensor([0.25, -0.5, 0.125, 0.75]))
        weights = machine.quadratic_coef
        weights.copy_(torch.arange(weights.numel()).view_as(weights) / 16)
    return machine


def test_repeated_distribution_does_not_move_adam(model):
    """Unequal phase counts with identical frequencies have zero learning signal."""
    states = torch.tensor([[1., 1., 1., 1.], [1., 0., 1., 0.]])
    before = [p.detach().clone() for p in model.parameters()]
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss = model.objective(states.repeat(500, 1), states)
    loss.backward()
    optimizer.step()
    for initial, parameter in zip(before, model.parameters()):
        torch.testing.assert_close(parameter, initial, atol=0, rtol=0)
        assert torch.count_nonzero(parameter.grad) == 0
    assert loss.item() == 0


def test_unequal_phases_match_double_energy_and_gradients(model):
    """Use independent per-row Hamiltonians as the reference, including soft data."""
    positive = torch.tensor([[1., 0.25, 0., 1.], [0., 1., 0.5, 0.], [1., 0., 1., 1.]])
    negative = torch.eye(4)
    loss = model.objective(positive, negative)
    weights = list(model.parameters())
    actual = torch.autograd.grad(loss, weights)
    model.double()
    expected = model(positive.double()).mean() - model(negative.double()).mean()
    reference = torch.autograd.grad(expected, list(model.parameters()))
    torch.testing.assert_close(loss, expected.float(), atol=1e-6, rtol=1e-6)
    for gradient, target in zip(actual, reference):
        torch.testing.assert_close(gradient, target.float(), atol=1e-7, rtol=1e-6)


def test_objective_respects_energy_hooks(model):
    """Forward hooks can change each phase's energy."""
    positive, negative = torch.ones(3, 4), torch.zeros(2, 4)
    expected = 2 * (model(positive).mean() - model(negative).mean())
    with model.register_forward_hook(lambda _module, _args, energy: energy * 2):
        torch.testing.assert_close(model.objective(positive, negative), expected)


def test_subclass_energy_is_preserved():
    """Custom Hamiltonians still determine the contrastive loss."""
    class CustomMachine(BoltzmannMachine):
        """Add a field outside the usual quadratic parameters."""

        def forward(self, s_all):
            return super().forward(s_all) + s_all[:, 0]

    custom = CustomMachine(4, device="cpu")
    positive, negative = torch.ones(3, 4), torch.zeros(2, 4)
    expected = custom(positive).mean() - custom(negative).mean()
    torch.testing.assert_close(custom.objective(positive, negative), expected)


def test_differentiable_states_keep_both_input_gradients(model):
    """Continuous callers can still differentiate the per-state Hamiltonian."""
    positive = torch.eye(4, requires_grad=True)
    negative = torch.ones(2, 4, requires_grad=True)
    reference = model(positive).mean() - model(negative).mean()
    expected = torch.autograd.grad(reference, (positive, negative))
    actual = torch.autograd.grad(model.objective(positive, negative), (positive, negative))
    torch.testing.assert_close(actual, expected)
