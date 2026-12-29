"""Cancellation between a Bernoulli interaction and its bias in GBRBM energies."""

import pytest
import torch

from kaiwu.torch_plugin.bm.gbrbm import GaussianBernoulliRestrictedBoltzmannMachine


@pytest.mark.parametrize("gaussian_visible", [True, False])
@pytest.mark.parametrize("dtype,scale", [(torch.bfloat16, 16.0), (torch.float32, 4096.0)])
def test_cancelling_field_preserves_other_units(gaussian_visible, dtype, scale):
    """The three Bernoulli fields at the Gaussian mean are 0, 1 and 1/2."""
    model = GaussianBernoulliRestrictedBoltzmannMachine(
        1 if gaussian_visible else 3,
        3 if gaussian_visible else 1,
        is_visible_gaussian=gaussian_visible,
        quadratic_coef=torch.tensor([[scale, 1.0 / scale, 0.0]], dtype=dtype),
        linear_bias=torch.tensor([-scale * scale, 0.0, 0.5], dtype=dtype),
        device="cpu",
        dtype=dtype,
    )
    with torch.no_grad():
        model.mu.fill_(scale)

    states = torch.tensor([[scale, 1, 1, 0], [scale, 0, 0, 1]], dtype=dtype)
    expected = torch.tensor([-1.0, -0.5], dtype=dtype)
    torch.testing.assert_close(model(states), expected)

    # Enumerate all eight binary states to check the positive phase independently.
    bits = torch.cartesian_prod(*[torch.arange(2, dtype=torch.float64)] * 3)
    energies = -bits[:, 1] - 0.5 * bits[:, 2]
    mean_energy = energies @ (-energies).softmax(0)
    actual = model.positive_phase_energy_expectation(states[:1, :1])
    torch.testing.assert_close(actual, mean_energy.reshape(1).to(dtype))

    # A squared energy-gap loss should move the second bias down.
    gap = model.objective(states[:1], states[1:])
    assert gap.item() == -0.5
    (0.5 * gap.square()).backward()
    assert model.linear_bias.grad[1].item() == 0.5


@pytest.mark.parametrize(
    "dtype,x,w,bias,expected",
    [(torch.float16, 200, 200, 40000, -60000), (torch.float32, 4096, 2048, 0.5, -0.5)],
)
def test_gaussian_cost_cancels_a_large_interaction(dtype, x, w, bias, expected):
    """Adding the two fields before subtracting the cost would lose this result."""
    model = GaussianBernoulliRestrictedBoltzmannMachine(
        1, 1, dtype=dtype, device="cpu",
        quadratic_coef=torch.tensor([[w]], dtype=dtype),
        linear_bias=torch.tensor([bias], dtype=dtype),
    )
    with torch.no_grad():
        model.mu.zero_()
    state = torch.tensor([[x, 1.0]], dtype=dtype)
    reference = torch.tensor([expected], dtype=dtype)
    torch.testing.assert_close(model(state), reference)
    torch.testing.assert_close(model.positive_phase_energy_expectation(state[:, :1]), reference)


def test_second_gaussian_contribution_survives_cancellation():
    """The first coordinate cancels exactly, leaving 1/2 minus the bias."""
    model = GaussianBernoulliRestrictedBoltzmannMachine(
        2, 1, device="cpu", quadratic_coef=torch.tensor([[2048.0], [0.0]]),
        linear_bias=torch.tensor([0.25]),
    )
    with torch.no_grad():
        model.mu.zero_()
    state = torch.tensor([[4096.0, 1.0, 1.0]])
    torch.testing.assert_close(model(state), torch.tensor([0.25]))
    torch.testing.assert_close(
        model.positive_phase_energy_expectation(state[:, :2]), torch.tensor([0.25])
    )


@pytest.mark.parametrize("gaussian_visible", [True, False])
def test_log_variance_gradient_stays_finite_before_branch_accumulation(gaussian_visible):
    """Each variance derivative fits in FP16, but their sum overflows before exp backward."""
    model = GaussianBernoulliRestrictedBoltzmannMachine(
        1, 1, is_visible_gaussian=gaussian_visible, dtype=torch.float16, device="cpu",
        quadratic_coef=torch.tensor([[-2.5]]), linear_bias=torch.zeros(1),
    )
    with torch.no_grad():
        model.mu.zero_()
        model.log_var.fill_(torch.tensor(0.01).log().item())
    state = torch.tensor([[2.0, 1.0]], dtype=torch.float16)
    energy = model(state)
    energy.sum().backward()
    # E = (2**2 / 2 + 2 * 2.5) / var, so dE / dlog_var = -E.
    torch.testing.assert_close(model.log_var.grad, -energy.detach(), rtol=1e-3, atol=0)


def test_bernoulli_width_is_not_broadcast():
    """One supplied bit cannot serve as the entire two-bit partition."""
    model = GaussianBernoulliRestrictedBoltzmannMachine(1, 2, device="cpu")
    with pytest.raises(ValueError, match="joint state"):
        model(torch.ones(1, 2))


@pytest.mark.parametrize("gaussian_visible", [True, False])
@pytest.mark.parametrize(
    "dtype,y1,y2",
    [
        (torch.float16, -0.125, 0.3125),
        (torch.bfloat16, -0.125, 0.3125),
        (torch.bfloat16, 0.78125, -0.5),  # Both round to the same BF16 value.
    ],
)
def test_marginal_energy_ranks_two_observations(gaussian_visible, dtype, y1, y2):
    """A shared cost of 32 cancels a field of 32 in both observations."""
    weights = torch.diag(torch.tensor([4.0, 1.0]))
    bias = torch.tensor([0.0, -2.0])
    model = GaussianBernoulliRestrictedBoltzmannMachine(
        2, 2, is_visible_gaussian=gaussian_visible, dtype=dtype, device="cpu",
        quadratic_coef=weights, linear_bias=bias,
    )
    with torch.no_grad():
        model.mu.zero_()
        model.log_var.zero_()
    samples = torch.tensor([[8.0, y1], [8.0, y2]], dtype=dtype)

    # Enumerate the four binary states independently in double precision.
    x = samples.double()
    bits = torch.cartesian_prod(*[torch.arange(2, dtype=torch.float64)] * 2)
    fields = x @ weights.double() + bias.double()
    joint = 0.5 * x.square().sum(dim=1, keepdim=True) - fields @ bits.T
    expected = -torch.logsumexp(-joint, dim=1)
    actual = model.marginal_energy(samples)
    torch.testing.assert_close(actual, expected.to(dtype), rtol=0, atol=0)


@pytest.mark.parametrize(
    "dtype,first,second,delta",
    [
        (torch.float16, 4, 6, 2.0**-7),
        (torch.bfloat16, 4, 6, 2.0**-4),
        (torch.float32, 6, 10, 2.0**-19),
    ],
)
def test_marginal_energy_preserves_bias_before_softplus(dtype, first, second, delta):
    """The occupied bit has energy delta for both readings."""
    weight = (first + second) / 2
    bias = -first * second / 2 - delta
    model = GaussianBernoulliRestrictedBoltzmannMachine(
        1, 1, device="cpu", dtype=dtype, quadratic_coef=torch.tensor([[weight]]),
        linear_bias=torch.tensor([bias]),
    )
    with torch.no_grad():
        model.mu.zero_()
    x = torch.tensor([[first], [second]], dtype=dtype)

    # Sum over the two binary states. The empty bit favors the smaller reading.
    empty = x.double().square() / 2
    joint = torch.cat((empty, torch.full_like(empty, delta)), dim=1)
    expected = -torch.logsumexp(-joint, dim=1)
    scores = model.marginal_energy(x)
    assert scores[0] < scores[1]
    torch.testing.assert_close(scores, expected.to(dtype), rtol=2e-6, atol=0)


def test_marginal_energy_keeps_small_partition_correction():
    """The two joint energies are 32 and 0, giving a small negative score."""
    model = GaussianBernoulliRestrictedBoltzmannMachine(
        1, 1, device="cpu", quadratic_coef=torch.tensor([[4.0]]),
        linear_bias=torch.zeros(1),
    )
    with torch.no_grad():
        model.mu.zero_()
    score = model.marginal_energy(torch.tensor([[8.0]]))
    expected = -torch.tensor([-32.0]).exp().log1p()
    torch.testing.assert_close(score, expected, rtol=1e-6, atol=0)


@pytest.mark.parametrize(
    "dtype,weight", [(torch.bfloat16, 2.0), (torch.float16, 2.25),
                     (torch.float32, 3.0), (torch.float32, 0.0)]
)
def test_positive_phase_retains_rare_empty_state(dtype, weight):
    """The occupied state costs zero, but the empty state still contributes."""
    model = GaussianBernoulliRestrictedBoltzmannMachine(
        1, 1, device="cpu", dtype=dtype, quadratic_coef=torch.tensor([[weight]]),
        linear_bias=torch.zeros(1),
    )
    with torch.no_grad():
        model.mu.zero_()
    sample = torch.tensor([[2 * weight]], dtype=dtype)
    energies = torch.tensor([2 * weight**2, 0.0], dtype=torch.float64)
    expected = energies @ (-energies).softmax(0)
    score = model.positive_phase_energy_expectation(sample)
    torch.testing.assert_close(score, expected.reshape(1).to(dtype), atol=0, rtol=1e-6)
    score.sum().backward()
    torch.testing.assert_close(model.linear_bias.grad, -(-energies).softmax(0)[1:].to(dtype))
