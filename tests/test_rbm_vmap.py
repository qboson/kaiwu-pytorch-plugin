"""Tests for torch.func.vmap compatibility in RestrictedBoltzmannMachine."""

import torch

from kaiwu.torch_plugin import RestrictedBoltzmannMachine


def _make_rbm() -> RestrictedBoltzmannMachine:
    torch.manual_seed(7)
    rbm = RestrictedBoltzmannMachine(num_visible=4, num_hidden=3, device="cpu")
    with torch.no_grad():
        rbm.quadratic_coef.copy_(torch.randn_like(rbm.quadratic_coef) * 0.25)
        rbm.linear_bias.copy_(torch.randn_like(rbm.linear_bias) * 0.2)
    return rbm


def test_vmap_get_hidden_matches_eager_and_supports_grad():
    """vmap over get_hidden should work out-of-place and match eager outputs."""
    rbm = _make_rbm()
    batches = torch.randn(3, 5, 4)

    vmapped = torch.func.vmap(lambda x: rbm.get_hidden(x, requires_grad=False))(batches)
    expected = torch.stack(
        [rbm.get_hidden(batch, requires_grad=False) for batch in batches], dim=0
    )
    torch.testing.assert_close(vmapped, expected)
    assert not vmapped.requires_grad

    # Per-sample vmap with requires_grad=True and jacrev / grad
    single_inputs = torch.randn(6, 4)
    vmapped_grad = torch.func.vmap(lambda x: rbm.get_hidden(x, requires_grad=True))(
        single_inputs
    )
    expected_grad = rbm.get_hidden(single_inputs, requires_grad=True)
    torch.testing.assert_close(vmapped_grad, expected_grad)
    assert vmapped_grad.requires_grad

    def loss_fn(x):
        return rbm.get_hidden(x, requires_grad=True).sum()

    per_sample_grads = torch.func.vmap(torch.func.grad(loss_fn))(single_inputs)
    single_inputs_grad = single_inputs.clone().requires_grad_(True)
    expected_grads = torch.autograd.grad(
        loss_fn(single_inputs_grad), single_inputs_grad
    )[0]
    torch.testing.assert_close(per_sample_grads, expected_grads)


def test_vmap_get_hidden_bernoulli():
    """vmap over stochastic get_hidden(bernoulli=True) should produce binary spins."""
    rbm = _make_rbm()
    batches = torch.randn(3, 5, 4)

    torch.manual_seed(11)
    vmapped = torch.func.vmap(
        lambda x: rbm.get_hidden(x, requires_grad=False, bernoulli=True),
        randomness="different",
    )(batches)
    assert vmapped.shape == (3, 5, 7)
    torch.testing.assert_close(vmapped[..., :4], batches)
    hidden = vmapped[..., 4:]
    assert torch.all((hidden == 0.0) | (hidden == 1.0))


def test_vmap_get_visible_matches_eager_and_bernoulli():
    """vmap over get_visible should work out-of-place for prob and Bernoulli modes."""
    rbm = _make_rbm()
    batches = torch.randn(3, 5, 3)

    vmapped = torch.func.vmap(lambda h: rbm.get_visible(h, bernoulli=False))(batches)
    expected = torch.stack(
        [rbm.get_visible(batch, bernoulli=False) for batch in batches], dim=0
    )
    torch.testing.assert_close(vmapped, expected)
    assert not vmapped.requires_grad

    torch.manual_seed(13)
    vmapped_bern = torch.func.vmap(
        lambda h: rbm.get_visible(h, bernoulli=True),
        randomness="different",
    )(batches)
    assert vmapped_bern.shape == (3, 5, 7)
    torch.testing.assert_close(vmapped_bern[..., 4:], batches)
    visible = vmapped_bern[..., :4]
    assert torch.all((visible == 0.0) | (visible == 1.0))
