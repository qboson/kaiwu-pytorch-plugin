"""Training signals through the RBM hidden conditional."""

import math

import pytest
import torch

from kaiwu.torch_plugin import RestrictedBoltzmannMachine


def _one_hidden_unit(dtype, weight, bias):
    return RestrictedBoltzmannMachine(
        1,
        1,
        quadratic_coef=torch.tensor([[weight]], dtype=dtype),
        linear_bias=torch.tensor([0, bias], dtype=dtype),
        device="cpu",
    )


@pytest.mark.parametrize(
    "dtype, logit, tolerance",
    [
        (torch.bfloat16, 7, 0.005),
        (torch.float16, 10, 0.001),
        (torch.float32, 20, 1e-6),
        (torch.float64, 40, 1e-12),
    ],
)
def test_saturated_hidden_probability_still_updates_weight(dtype, logit, tolerance):
    """A valid SGD step survives even when the returned probability is one."""
    rbm = _one_hidden_unit(dtype, 0, logit)
    optimizer = torch.optim.SGD(rbm.parameters(), lr=1)
    visible = torch.ones(1, 1, dtype=dtype)
    hidden = rbm.get_hidden(visible, requires_grad=True)[0, 1]
    assert hidden.item() == 1
    (hidden.square() / 2).backward()
    optimizer.step()

    tail = math.exp(-logit)
    slope = tail / (1 + tail) ** 2
    assert rbm.quadratic_coef.item() == pytest.approx(-slope, rel=tolerance, abs=0)
    assert rbm.linear_bias.grad[1].item() == pytest.approx(slope, rel=tolerance, abs=0)
    assert rbm.linear_bias.grad[0].item() == 0


@pytest.mark.parametrize("logit", [-20.0, -1.0, 0.0, 1.0, 20.0])
def test_hidden_input_gradient_and_curvature(logit):
    """Compare both derivatives with the analytic logistic function."""
    rbm = _one_hidden_unit(torch.float32, 2, logit - 2)
    visible = torch.ones(1, 1, requires_grad=True)
    output = rbm.get_hidden(visible, requires_grad=True)
    reference = rbm.get_hidden(visible)
    assert not reference.requires_grad
    torch.testing.assert_close(output, reference, rtol=0, atol=0)
    (first,) = torch.autograd.grad(output[0, 1], visible, create_graph=True)
    (second,) = torch.autograd.grad(first, visible)

    tail = math.exp(-abs(logit))
    slope = tail / (1 + tail) ** 2
    assert first.item() == pytest.approx(2 * slope, rel=1e-6, abs=0)
    curvature = -4 * slope * math.tanh(logit / 2)
    assert second.item() == pytest.approx(curvature, rel=1e-5, abs=0)


def test_bernoulli_hidden_draws_keep_the_same_random_stream():
    """Enabling gradients must not add draws or differentiate a hard sample."""
    rbm = _one_hidden_unit(torch.float32, 1, 0)
    visible = torch.ones(16, 1)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        expected = rbm.get_hidden(visible, bernoulli=True)
        following = torch.rand(4)
        torch.random.default_generator.manual_seed(42)
        actual = rbm.get_hidden(visible, requires_grad=True, bernoulli=True)
        assert not actual.requires_grad
        assert torch.equal(actual, expected)
        assert torch.equal(torch.rand(4), following)


def test_mixed_batch_does_not_reverse_sgd_direction():
    """Two positive logits must outweigh one equally large negative logit."""
    rbm = RestrictedBoltzmannMachine(
        2,
        1,
        quadratic_coef=torch.tensor([[0.0], [14.0]], dtype=torch.bfloat16),
        linear_bias=torch.tensor([0.0, 0.0, -7.0], dtype=torch.bfloat16),
        device="cpu",
    )
    visible = torch.tensor([[1, 1], [1, 1], [1, 0]], dtype=torch.bfloat16)
    target = torch.tensor([0.0, 0.0, 1.0])
    optimizer = torch.optim.SGD(rbm.parameters(), lr=1)
    hidden = rbm.get_hidden(visible, requires_grad=True)[:, -1]
    (0.5 * (hidden - target).square().sum()).backward()
    optimizer.step()

    # The first weight affects every row equally. Estimate its loss derivative
    # independently by central differences on the unrounded binary inputs.
    def objective(weight):
        logits = visible[:, 1].double() * 14 - 7 + weight
        return 0.5 * (torch.sigmoid(logits) - target).square().sum().item()

    step = 1e-4
    reference = (objective(-step) - objective(step)) / (2 * step)
    assert reference < 0
    assert rbm.quadratic_coef[0, 0].item() == pytest.approx(reference, rel=0.01)
