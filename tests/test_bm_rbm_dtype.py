"""Regression tests for BM/RBM dtype preservation in sampling and inference."""

import numpy as np
import pytest
import torch

from kaiwu.torch_plugin import BoltzmannMachine, RestrictedBoltzmannMachine


class DummySampler:
    """Deterministic Ising sampler for BM/RBM dtype tests."""

    def solve(self, ising_mat):
        return np.ones((2, ising_mat.shape[0]), dtype=np.float32)


@pytest.mark.parametrize(
    "method,dtype",
    [
        ("double", torch.float64),
        ("half", torch.float16),
        ("bfloat16", torch.bfloat16),
    ],
)
def test_boltzmann_machine_preserves_parameter_dtype(method, dtype):
    """BoltzmannMachine sampling and Ising helpers must honor non-float32 dtypes."""
    bm = getattr(BoltzmannMachine(4, device=torch.device("cpu")), method)()
    sampler = DummySampler()

    sampled = bm.sample(sampler)
    assert sampled.dtype == dtype
    assert bm(sampled).dtype == dtype

    gibbs_uncond = bm.gibbs_sample(num_steps=2, num_sample=2)
    assert gibbs_uncond.dtype == dtype
    assert bm(gibbs_uncond).dtype == dtype

    s_visible = torch.ones(2, 2, dtype=dtype)
    gibbs_cond = bm.gibbs_sample(num_steps=2, s_visible=s_visible)
    assert gibbs_cond.dtype == dtype
    assert bm(gibbs_cond).dtype == dtype

    cond = bm.condition_sample(sampler, s_visible)
    assert cond.dtype == dtype
    assert bm(cond).dtype == dtype
    assert bm.objective(gibbs_cond, sampled).dtype == dtype


@pytest.mark.parametrize(
    "method,dtype",
    [
        ("double", torch.float64),
        ("half", torch.float16),
        ("bfloat16", torch.bfloat16),
    ],
)
@pytest.mark.parametrize("bernoulli", [False, True])
def test_restricted_boltzmann_machine_preserves_parameter_dtype(method, dtype, bernoulli):
    """RBM inference and sampling must honor non-float32 parameter dtypes."""
    rbm = getattr(RestrictedBoltzmannMachine(2, 2, device=torch.device("cpu")), method)()
    sampler = DummySampler()

    s_visible = torch.rand(3, 2, dtype=dtype)
    hidden = rbm.get_hidden(s_visible, bernoulli=bernoulli)
    assert hidden.dtype == dtype
    assert rbm(hidden).dtype == dtype

    s_hidden = torch.rand(3, 2, dtype=dtype)
    visible = rbm.get_visible(s_hidden, bernoulli=bernoulli)
    assert visible.dtype == dtype
    assert rbm(visible).dtype == dtype

    sampled = rbm.sample(sampler)
    assert sampled.dtype == dtype
    assert rbm(sampled).dtype == dtype
    assert rbm.objective(hidden, sampled).dtype == dtype


def test_rbm_double_ising_matrix_preserves_float64_precision():
    """RBM.get_ising_matrix() must not truncate float64 weights to float32."""
    rbm = RestrictedBoltzmannMachine(2, 2, device=torch.device("cpu")).double()
    with torch.no_grad():
        rbm.quadratic_coef.copy_(
            torch.tensor(
                [[0.1234567890123, -0.2345678901234], [0.3456789012345, -0.4567890123456]],
                dtype=torch.float64,
            )
        )
        rbm.linear_bias.copy_(
            torch.tensor(
                [0.1111111111111, -0.2222222222222, 0.3333333333333, -0.4444444444444],
                dtype=torch.float64,
            )
        )

    ising_mat = rbm.get_ising_matrix()
    assert ising_mat.dtype == np.float64
    np.testing.assert_allclose(
        ising_mat[:2, 2:-1],
        (rbm.quadratic_coef / 8).detach().numpy(),
        rtol=0.0,
        atol=1e-15,
    )
