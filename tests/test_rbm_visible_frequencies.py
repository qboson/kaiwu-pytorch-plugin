"""Verify the initialized prior against an enumerated joint distribution."""
from itertools import product

import pytest
import torch

from kaiwu.torch_plugin import RestrictedBoltzmannMachine


def test_visible_marginals_with_constant_and_fractional_columns():
    model = RestrictedBoltzmannMachine(3, 2, torch.zeros(3, 2), torch.arange(5.).clone(),
                                       device=torch.device("cpu")).double()
    parameter = model.linear_bias
    data = torch.tensor([[0., 1., 0.25], [0., 1., 0.5], [0., 1., 1.]], requires_grad=True)
    model.initialize_visible_bias(data, pseudocount=1)
    states = torch.tensor(list(product([0., 1.], repeat=5)), dtype=torch.float64)
    marginal = (-model(states)).softmax(0) @ states[:, :3]
    torch.testing.assert_close(marginal, (data.double().sum(0) + 1) / 5)
    assert model.linear_bias is parameter
    torch.testing.assert_close(model.hidden_bias, torch.tensor([3., 4.], dtype=torch.float64))
    assert data.grad is None


def test_counts_wider_than_parameter_precision():
    model = RestrictedBoltzmannMachine(2, 1, device=torch.device("cpu")).half()
    weights = model.quadratic_coef.detach().clone()
    rows = torch.tensor([[1., 0.]], dtype=torch.float16).expand(70000, -1)
    model.initialize_visible_bias(rows)
    ref = torch.tensor(140001.).log().half()
    torch.testing.assert_close(model.visible_bias, torch.stack((ref, -ref)))
    torch.testing.assert_close(model.quadratic_coef, weights)
    saved = model.linear_bias.detach().clone()
    for invalid in [torch.empty(0, 2), torch.ones(2, 1), torch.tensor([[2., 0.]]),
                    torch.tensor([[float("nan"), 1.]])]:
        with pytest.raises(ValueError):
            model.initialize_visible_bias(invalid)
    with pytest.raises(ValueError):
        model.initialize_visible_bias(rows, pseudocount=0.)
    torch.testing.assert_close(model.linear_bias, saved)
