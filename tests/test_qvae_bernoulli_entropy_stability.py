"""Numerical regression for Bernoulli posterior entropy."""

import torch
import torch.nn.functional as F

from kaiwu.torch_plugin.quantum_ai.qvae_dist_util import FactorialBernoulliUtil


def test_entropy_and_gradient_match_float64_reference_for_finite_logits():
    logits = torch.tensor([-40., -20., -1., 0., 1., 20., 40.], requires_grad=True)
    entropy = FactorialBernoulliUtil(logits).entropy()
    gradient, = torch.autograd.grad(entropy.sum(), logits)

    reference_logits = logits.detach().double().requires_grad_()
    magnitude = reference_logits.abs()
    tail = torch.sigmoid(-magnitude)
    reference = -(tail * F.logsigmoid(-magnitude) + (1 - tail) * F.logsigmoid(magnitude))
    reference_gradient, = torch.autograd.grad(reference.sum(), reference_logits)

    torch.testing.assert_close(entropy.double(), reference, rtol=1e-5, atol=1e-25)
    torch.testing.assert_close(gradient.double(), reference_gradient, rtol=1e-5, atol=1e-25)


def test_entropy_has_correct_second_derivative_at_zero():
    logits = torch.tensor([0.0], requires_grad=True)
    entropy = FactorialBernoulliUtil(logits).entropy()
    first, = torch.autograd.grad(entropy.sum(), logits, create_graph=True)
    second, = torch.autograd.grad(first.sum(), logits)
    torch.testing.assert_close(first, torch.tensor([0.0]))
    torch.testing.assert_close(second, torch.tensor([-0.25]))
