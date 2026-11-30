"""Hamiltonian values and training gradients must survive low-precision execution."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from kaiwu.classical import BruteForceOptimizer
from kaiwu.torch_plugin import BoltzmannMachine, QVAE, RestrictedBoltzmannMachine


@pytest.fixture(autouse=True)
def single_thread():
    """Keep small CPU controls deterministic without changing later tests."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng():
        yield
    torch.set_num_threads(previous)


def small_model(kind, dtype):
    """Include inactive lower-triangular entries in the full BM control."""
    if kind == "bm":
        weights = torch.tensor(
            [[8.0, 0.25, -0.5, 0.75], [9.0, 8.0, 0.5, -0.25],
             [9.0, 9.0, 8.0, 0.125], [9.0, 9.0, 9.0, 8.0]], dtype=dtype,
        )
        model_class, dimensions = BoltzmannMachine, (4,)
    else:
        weights = torch.tensor([[0.25, -0.5], [0.75, 0.125]], dtype=dtype)
        model_class, dimensions = RestrictedBoltzmannMachine, (2, 2)
    return model_class(
        *dimensions, quadratic_coef=weights,
        linear_bias=torch.tensor([0.125, -0.25, 0.5, -0.75], dtype=dtype), device="cpu",
    )


def reference_energy(kind, state, bias, weights):
    """Independent direct sums over the original binary-model Hamiltonians."""
    energy = -(state * bias).sum(dim=1)
    if kind == "bm":
        for first in range(4):
            for second in range(first + 1, 4):
                energy = energy - weights[first, second] * state[:, first] * state[:, second]
    else:
        for visible in range(2):
            for hidden in range(2):
                energy = energy - (weights[visible, hidden]
                                   * state[:, visible] * state[:, hidden + 2])
    return energy


@pytest.mark.parametrize("kind", ["bm", "rbm"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_energy_and_gradients_match_independent_float64_hamiltonian(kind, dtype):
    """Promotion retains parameter/input gradients and the original energy definition."""
    model = small_model(kind, dtype)
    state = torch.tensor([[0.25, 0.75, 0.5, 1.0], [1.0, 0.5, 0.0, 0.25]],
                         dtype=dtype, requires_grad=True)
    ref_state = state.detach().double().requires_grad_()
    ref_bias = model.linear_bias.detach().double().requires_grad_()
    ref_weights = model.quadratic_coef.detach().double().requires_grad_()
    expected = reference_energy(kind, ref_state, ref_bias, ref_weights)
    actual = model(state)
    expected_dtype = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
    assert actual.dtype == expected_dtype
    torch.testing.assert_close(actual.double(), expected, rtol=1e-7, atol=1e-7)
    actual_gradients = torch.autograd.grad(actual.sum(),
                                         (state, model.linear_bias, model.quadratic_coef))
    expected_gradients = torch.autograd.grad(expected.sum(),
                                           (ref_state, ref_bias, ref_weights))
    for actual_grad, expected_grad in zip(actual_gradients, expected_gradients):
        assert actual_grad.dtype == dtype
        assert torch.isfinite(actual_grad).all()
        torch.testing.assert_close(actual_grad, expected_grad.to(dtype), rtol=1e-5, atol=1e-5)
    assert state.dtype == model.linear_bias.dtype == model.quadratic_coef.dtype == dtype


@pytest.mark.parametrize("parameter_dtype", [torch.float16, torch.float32])
def test_finite_dense_bm_energy_does_not_overflow_before_half_factor(parameter_dtype):
    """The symmetric sum is 130560, but the actual energy is representable -65280."""
    count = 256
    model = BoltzmannMachine(
        count, quadratic_coef=torch.full((count, count), 2.0, dtype=parameter_dtype),
        linear_bias=torch.zeros(count, dtype=parameter_dtype), device="cpu",
    )
    state = torch.ones(1, count, dtype=torch.float16)
    with torch.autocast("cpu", dtype=torch.float16, enabled=parameter_dtype == torch.float32):
        actual = model(state)
    expected = -2.0 * count * (count - 1) / 2
    assert actual.dtype == torch.float32
    assert torch.isfinite(actual).all()
    assert actual.item() == expected
    actual.sum().backward()
    torch.testing.assert_close(model.linear_bias.grad, -torch.ones_like(model.linear_bias))
    torch.testing.assert_close(model.quadratic_coef.grad,
                               -torch.ones_like(model.quadratic_coef).triu(1))


@pytest.mark.parametrize("parameter_dtype", [torch.float16, torch.float32])
def test_inactive_rbm_hidden_unit_does_not_multiply_overflowed_field(parameter_dtype):
    """A large field on an off hidden unit contributes exactly zero energy."""
    model = RestrictedBoltzmannMachine(
        2, 1, quadratic_coef=torch.full((2, 1), 40000.0, dtype=parameter_dtype),
        linear_bias=torch.zeros(3, dtype=parameter_dtype), device="cpu",
    )
    state = torch.tensor([[1.0, 1.0, 0.0]], dtype=torch.float16)
    with torch.autocast("cpu", dtype=torch.float16, enabled=parameter_dtype == torch.float32):
        actual = model(state)
    assert actual.dtype == torch.float32
    assert actual.item() == 0.0
    actual.sum().backward()
    torch.testing.assert_close(model.quadratic_coef.grad,
                               torch.zeros_like(model.quadratic_coef))
    torch.testing.assert_close(model.linear_bias.grad, -state[0].to(parameter_dtype))


@pytest.mark.parametrize("kind", ["bm", "rbm"])
@pytest.mark.parametrize("amp_dtype", [torch.float16, torch.bfloat16])
def test_autocast_preserves_float32_energy_and_restores_caller_context(kind, amp_dtype):
    """The surrounding network may stay under AMP while its energy loss stays FP32."""
    model = small_model(kind, torch.float32)
    state = torch.tensor([[0.2, 0.7, 0.3, 0.9]])
    expected = reference_energy(kind, state.double(), model.linear_bias.double(),
                                model.quadratic_coef.double())
    with torch.autocast("cpu", dtype=amp_dtype):
        assert torch.is_autocast_enabled("cpu")
        actual = model(state)
        assert torch.is_autocast_enabled("cpu")
        assert torch.get_autocast_dtype("cpu") == amp_dtype
    assert not torch.is_autocast_enabled("cpu")
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual.double(), expected, rtol=1e-6, atol=1e-7)


def test_native_bruteforce_samples_and_contrastive_objective_under_autocast():
    """Use the real Kaiwu solver; the finite positive-state energy is 5."""
    model = BoltzmannMachine(
        3, quadratic_coef=torch.tensor([[0.0, 40000.0, 40000.0],
                                        [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        linear_bias=torch.tensor([-80000.0, -2.0, -3.0]), device="cpu",
    )
    positive = torch.ones(1, 3)
    with torch.autocast("cpu", dtype=torch.float16):
        negative = model.sample(BruteForceOptimizer())
        loss = model.objective(positive, negative)
    assert negative.shape[0] > 0
    assert torch.equal(negative, torch.zeros_like(negative))
    assert loss.dtype == torch.float32
    assert loss.item() == 5.0
    loss.backward()
    torch.testing.assert_close(model.linear_bias.grad, -torch.ones(3))
    torch.testing.assert_close(model.quadratic_coef.grad,
                               torch.tensor([[0.0, -1.0, -1.0],
                                             [0.0, 0.0, -1.0], [0.0, 0.0, 0.0]]))


def test_symmetrized_coefficient_override_is_preserved():
    """A numerical fix must not bypass the existing subclass customization point."""
    class ScaledModel(BoltzmannMachine):
        """Scale the existing symmetric interaction matrix."""

        def symmetrized_quadratic_coef(self):
            return 3 * super().symmetrized_quadratic_coef()

    model = ScaledModel(
        2, quadratic_coef=torch.tensor([[0.0, 0.5], [0.0, 0.0]], dtype=torch.float16),
        linear_bias=torch.zeros(2, dtype=torch.float16), device="cpu",
    )
    assert model(torch.ones(1, 2, dtype=torch.float16)).item() == -1.5


def test_meta_energy_shape_without_unsupported_autocast_context():
    """Shape inference on meta tensors still works when no autocast backend exists."""
    model = small_model("bm", torch.float16).to("meta")
    output = model(torch.ones(2, 4, dtype=torch.float16, device="meta"))
    assert output.device.type == "meta"
    assert output.shape == (2,)
    assert output.dtype == torch.float32


def test_qvae_kl_and_sgd_remain_finite_with_amp_encoder_outputs():
    """Exercise a real QVAE; only its high-dimensional sampler boundary is controlled."""
    latent = 256
    encoder, decoder = torch.nn.Linear(4, latent), torch.nn.Linear(latent, 4)
    with torch.no_grad():
        encoder.weight.fill_(0.01)
        encoder.bias.fill_(5.0)
        decoder.weight.fill_(0.001)
        decoder.bias.zero_()
    prior = BoltzmannMachine(
        latent, quadratic_coef=torch.full((latent, latent), 2.0),
        linear_bias=torch.zeros(latent), device="cpu",
    )

    def all_up(matrix):
        """Return known full binary states via KPP's ordinary Ising/gauge decoder."""
        return np.ones((2, len(matrix)), dtype=np.float32)

    config = SimpleNamespace(num_latent_units=latent, loss_type="mse", dist_beta=2.0,
                             kl_beta=0.001, weight_decay=0.0)
    model = QVAE(4, torch.nn.ReLU(), config, encoder=encoder, decoder=decoder,
                 bm=prior, sampler=SimpleNamespace(solve=all_up))
    inputs = torch.tensor([[0.1, 0.4, 0.8, 0.2], [0.9, 0.2, 0.3, 0.7]])
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
    initial_encoder_weight = encoder.weight.detach().clone()
    for _ in range(3):
        torch.manual_seed(23)
        optimizer.zero_grad()
        with torch.autocast("cpu", dtype=torch.float16):
            reconstruction, posterior, logits, _ = model(inputs)
            loss = model.loss(inputs, reconstruction, posterior)
            probability = torch.sigmoid(logits).double()
            # Uniform pair weights: sum_(i<j) 2*p_i*p_j = sum(p)^2 - sum(p^2).
            expected_positive = -(probability.sum(dim=1).square()
                                  - probability.square().sum(dim=1))
            expected_cross_entropy = expected_positive.mean() + latent * (latent - 1)
            actual_prior_loss = model.bm_loss(logits)
        assert logits.dtype == torch.float16
        assert loss.dtype == torch.float32 and torch.isfinite(loss)
        assert torch.isfinite(model.last_kl_loss)
        torch.testing.assert_close(actual_prior_loss.double(), expected_cross_entropy,
                                   rtol=1e-5, atol=0.02)
        loss.backward()
        for parameter in model.parameters():
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
        assert encoder.weight.grad.abs().sum() > 0
        optimizer.step()
        for parameter in model.parameters():
            assert torch.isfinite(parameter).all()
    assert not torch.equal(encoder.weight.detach(), initial_encoder_weight)
