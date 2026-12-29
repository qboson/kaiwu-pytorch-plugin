"""Check continuous and binary phase statistics against direct energy differences."""

import pytest
import torch

from kaiwu.torch_plugin.bm.gbrbm import GaussianBernoulliRestrictedBoltzmannMachine


def phase_pair():
    """Different distributions with the same moments in the GBRBM energy."""
    positive = torch.tensor([[0., 0.], [0., 1.], [3., 0.], [3., 1.], [3., 0.], [3., 1.]])
    negative = torch.tensor([[1., 0.], [1., 1.], [1., 0.], [1., 1.], [4., 0.], [4., 1.]])
    return positive, negative.repeat(2, 1)


def unit_model():
    """Set a small negative conditional field at v=1."""
    model = GaussianBernoulliRestrictedBoltzmannMachine(1, 1, device="cpu")
    with torch.no_grad():
        model.mu.zero_()
        model.log_var.zero_()
        model.quadratic_coef.fill_(1.)
        model.linear_bias.fill_(-1.0005)
    return model


def test_equal_moments_do_not_move_the_gaussian_or_flip_a_bit():
    """Adam must leave the model untouched even though the two samples differ."""
    model = unit_model()
    positive, negative = phase_pair()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    initial = [p.detach().clone() for p in model.parameters()]
    loss = model.objective(positive, negative)
    loss.backward()
    optimizer.step()

    assert loss.item() == 0
    observed = model.infer_from_gaussian(torch.ones(1, 1), no_random=True)
    assert observed[0, 1].item() == 0
    for param, before in zip(model.parameters(), initial):
        torch.testing.assert_close(param, before, rtol=0, atol=0)


def test_reversing_a_phase_cannot_flip_a_held_out_bit():
    """Dividing by three before squaring can create a false variance update."""
    model = unit_model()
    with torch.no_grad():
        model.linear_bias.fill_(-1.00025)
    positive = torch.tensor([[32768., 0.], [12288., 0.], [14336., 0.]])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss = model.objective(positive, positive.flip(0))
    loss.backward()
    optimizer.step()
    assert model.log_var.item() == 0
    assert model.infer_from_gaussian(torch.ones(1, 1), no_random=True)[0, 1].item() == 0


@pytest.mark.parametrize("offset", [0., 65536., -65536.])
def test_small_variance_keeps_permuted_observations_stationary(offset):
    """The same dyadic offsets in reverse order imply a zero contrast."""
    model = unit_model()
    with torch.no_grad():
        model.mu.fill_(offset)
        model.log_var.fill_(-18.)
    positive = torch.tensor([[1., 0.], [0.375, 0.], [0.4375, 0.]])
    positive[:, 0] += offset
    loss = model.objective(positive, positive.flip(0))
    loss.backward()
    assert loss.item() == 0
    assert model.log_var.grad.item() == 0


@pytest.mark.parametrize("offset", [2**20, -(2**20)])
def test_large_offset_does_not_swallow_a_real_second_moment_difference(offset):
    """The two means agree but one pair is farther from the center."""
    model = unit_model()
    with torch.no_grad():
        model.mu.fill_(offset)
    positive = torch.zeros(1024, 2)
    positive[:, 0] = offset
    negative = positive.clone()
    positive[0, 0] += 0.25
    positive[1, 0] -= 0.25
    loss = model.objective(positive, negative)
    loss.backward()
    expected = 0.25**2 / len(positive)
    assert loss.item() == expected
    assert model.log_var.grad.item() == -expected


def test_small_gaussian_shift_survives_the_phase_reduction():
    """Only one observation with its bit off changes the mean by delta / 6."""
    model = unit_model()
    positive, negative = phase_pair()
    delta = 2**-21
    positive[0, 0] = delta
    loss = model.objective(positive, negative)
    loss.backward()
    assert model.mu.grad.item() == pytest.approx(-delta / 6, rel=1e-6, abs=0)


@pytest.mark.parametrize("gaussian_visible", [True, False])
def test_moments_match_direct_double_precision_energies(gaussian_visible):
    """Exercise unequal widths, nonunit variances, soft bits and unequal batch sizes."""
    model = GaussianBernoulliRestrictedBoltzmannMachine(
        3, 2, is_visible_gaussian=gaussian_visible, device="cpu"
    )
    gen = torch.Generator().manual_seed(30)
    with torch.no_grad():
        for param in model.parameters():
            param.uniform_(-0.5, 0.5, generator=gen)
    positive, negative = torch.rand(23, 5, generator=gen).split((16, 7))
    loss = model.objective(positive, negative)

    def mean_energy(states):
        values = states[:, :model.num_gaussian].double()
        bits = states[:, model.num_gaussian:].double()
        gaussian = ((values - model.mu).square() / model.var).sum(1) / 2
        fields = (values / model.var) @ model.quadratic_coef.double() + model.linear_bias
        return (gaussian - (fields * bits).sum(1)).mean()

    expected = mean_energy(positive) - mean_energy(negative)
    torch.testing.assert_close(loss, expected.float())
    actual_grads = torch.autograd.grad(loss, tuple(model.parameters()))
    expected_grads = torch.autograd.grad(expected, tuple(model.parameters()))
    for actual, reference in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual, reference, rtol=1e-5, atol=1e-7)


def test_phase_hooks_see_both_batches_and_can_change_the_result():
    """A wrapper hook may supply an additional row cost."""
    model = unit_model()
    positive, negative = phase_pair()
    calls = []

    def cost(_module, args, output):
        calls.append(len(output))
        return output + args[0][:, 0].pow(3)

    handle = model.register_forward_hook(cost)
    try:
        loss = model.objective(positive, negative)
    finally:
        handle.remove()
    assert calls == [6, 12]
    assert loss.item() == pytest.approx(-4.)


def test_trainable_states_keep_the_forward_gradient():
    """Input gradients include the state-dependent Gaussian term."""
    model = unit_model()
    positive, negative = phase_pair()
    positive.requires_grad_()
    model.objective(positive, negative).backward()
    expected = (positive[:, 0] - positive[:, 1]) / 6
    torch.testing.assert_close(positive.grad[:, 0], expected)


def test_custom_energy_is_used_for_both_phases():
    """A subclass may depend on more than the first two Gaussian moments."""

    class CubicEnergy(GaussianBernoulliRestrictedBoltzmannMachine):
        """Use the third raw moment to distinguish the distributions."""

        def energy(self, s_all, enable_grad=False):
            return s_all[:, 0].pow(3)

    model = CubicEnergy(1, 1, device="cpu")
    assert model.objective(*phase_pair()).item() == -4.
