"""Check the gradient contract of the Gaussian-Bernoulli module and its energy API."""

import pytest
import torch

from kaiwu.torch_plugin import gbrbm


@pytest.fixture(params=[True, False], ids=["gaussian_visible", "bernoulli_visible"])
def model(request):
    gaussian_visible = request.param
    model = gbrbm.GaussianBernoulliRestrictedBoltzmannMachine(
        2 if gaussian_visible else 1,
        1 if gaussian_visible else 2,
        is_visible_gaussian=gaussian_visible,
        device="cpu",
    ).double()
    with torch.no_grad():
        model.mu.copy_(torch.tensor([0.25, -0.6], dtype=torch.float64))
        model.log_var.copy_(torch.log(torch.tensor([0.75, 1.5], dtype=torch.float64)))
        model.quadratic_coef.copy_(torch.tensor([[0.8], [-0.55]], dtype=torch.float64))
        model.linear_bias.copy_(torch.tensor([0.4], dtype=torch.float64))
    return model


@pytest.mark.parametrize("requires_grad", [True, False])
def test_no_grad_avoids_saving_backward_tensors(model, requires_grad):
    state = torch.tensor([[0.2, -1.1, 1.0]], dtype=torch.float64, requires_grad=requires_grad)
    saved = []

    def pack(tensor):
        saved.append(tensor)
        return tensor

    with torch.no_grad(), torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        output = model(state)
        objective = model.objective(state, state + 0.3)
        assert not torch.is_grad_enabled()

    assert not output.requires_grad and not objective.requires_grad
    assert not saved
    torch.testing.assert_close(output, model.energy(state))


@pytest.mark.parametrize("training", [True, False])
def test_nested_enable_grad_keeps_input_and_parameter_gradients(model, training):
    model.train(training)
    state = torch.tensor([[0.2, -1.1, 1.0]], dtype=torch.float64, requires_grad=True)
    inputs = (state, *model.parameters())
    with torch.no_grad():
        with torch.enable_grad():
            output = model(state)
            actual = torch.autograd.grad(output.sum(), inputs)
        assert not torch.is_grad_enabled()
    reference = model.energy(state, enable_grad=True)
    torch.testing.assert_close(output, reference)
    torch.testing.assert_close(actual, torch.autograd.grad(reference.sum(), inputs))


def test_explicit_energy_flag_still_overrides_ordinary_grad_mode(model):
    state = torch.zeros(1, 3, dtype=torch.float64)
    with torch.enable_grad():
        assert not model.energy(state).requires_grad
    with torch.no_grad():
        assert model.energy(state, enable_grad=True).requires_grad
    with torch.inference_mode():
        assert not model(state).requires_grad
        assert not model.energy(state, enable_grad=True).requires_grad
