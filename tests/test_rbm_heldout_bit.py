"""Check conditional RBM queries against the joint Hamiltonian."""

from itertools import product

import pytest
import torch

from kaiwu.torch_plugin import RestrictedBoltzmannMachine


def test_conditional_logits_and_gradients_match_enumeration():
    rbm = RestrictedBoltzmannMachine(3, 2, device=torch.device("cpu")).double()
    with torch.no_grad():
        rbm.quadratic_coef.copy_(torch.tensor([[1., -2.], [-0.5, 1.], [2., 0.5]]))
        rbm.linear_bias.copy_(torch.tensor([0.25, -0.75, 1., -1., 0.5]))
    x = torch.tensor([[1., 1., 0.], [1., 0., 0.], [0., 1., 1.]], dtype=torch.float64)
    columns = torch.tensor([0, 2, 1])
    hidden = torch.tensor(list(product((0., 1.), repeat=2)), dtype=x.dtype)
    log_mass = []
    for bit in (0., 1.):
        visible = x.scatter(1, columns[:, None], bit)
        states = torch.cat([visible.repeat_interleave(4, dim=0), hidden.repeat(3, 1)], dim=1)
        log_mass.append(torch.logsumexp(-rbm(states).view(3, 4), dim=1))
    expected = log_mass[1] - log_mass[0]
    actual = rbm.visible_conditional_logits(x, columns)
    torch.testing.assert_close(actual, expected)
    for got, want in zip(torch.autograd.grad(actual.sum(), tuple(rbm.parameters())),
                         torch.autograd.grad(expected.sum(), tuple(rbm.parameters()))):
        torch.testing.assert_close(got, want)
    masked = x.scatter(1, columns[:, None], float("nan"))
    torch.testing.assert_close(rbm.visible_conditional_logits(masked, columns), actual)


def test_small_change_with_large_hidden_field():
    rbm = RestrictedBoltzmannMachine(1, 1, device=torch.device("cpu"))
    with torch.no_grad():
        rbm.quadratic_coef.fill_(0.25)
        rbm.linear_bias.copy_(torch.tensor([0., 1e8]))
    logits = rbm.visible_conditional_logits(torch.ones(1, 1), torch.tensor([0]))
    torch.testing.assert_close(logits, torch.tensor([0.25]))


def test_one_query_per_visible_row():
    rbm = RestrictedBoltzmannMachine(2, 3, device=torch.device("cpu"))
    with pytest.raises(ValueError, match="visible"):
        rbm.visible_conditional_logits(torch.ones(1, 3), torch.tensor([0]))
    with pytest.raises(ValueError, match="indices"):
        rbm.visible_conditional_logits(torch.ones(2, 2), torch.tensor([0]))
