# -*- coding: utf-8 -*-
"""Tests for the sampling baselines and the sparse bipartite kernel."""

import itertools

import torch

from kaiwu.torch_plugin import BoltzmannMachine, RestrictedBoltzmannMachine
from kaiwu.torch_plugin.bm.hybrid_sampling import (
    DenseBitGibbsKernel,
    SparseBipartiteGibbsKernel,
    as_gibbs_kernel,
    coupled_unbiased_estimate,
    gibbs_sample,
)
from kaiwu.torch_plugin.bm.sampling_baselines import (
    LangevinSimulatedBifurcation,
    TrajectoryTempering,
    estimate_effective_temperature,
)


def _exact_probs(kernel, beta=1.0):
    n = kernel.num_nodes
    states = torch.tensor(
        list(itertools.product([0.0, 1.0], repeat=n)), dtype=torch.float32
    )
    energies = kernel.energy(states)
    probs = torch.softmax(-beta * energies, dim=0)
    return states, energies, probs


def test_sparse_kernel_matches_dense_energy():
    torch.manual_seed(0)
    n_a, n_b = 3, 2
    edge_a = torch.tensor([0, 0, 1, 1, 2, 2])
    edge_b = torch.tensor([0, 1, 0, 1, 0, 1])
    weights = torch.tensor([0.4, -0.7, 0.9, 0.2, -0.3, 0.5])
    bias = torch.randn(n_a + n_b)
    sparse_kernel = SparseBipartiteGibbsKernel(n_a, n_b, edge_a, edge_b, weights, bias)

    W = torch.zeros(n_a + n_b, n_a + n_b)
    for a, b, w in zip(edge_a.tolist(), edge_b.tolist(), weights.tolist()):
        W[a, n_a + b] = w
        W[n_a + b, a] = w
    dense_kernel = DenseBitGibbsKernel(W, bias)
    states = torch.randint(0, 2, (17, n_a + n_b)).float()
    assert torch.allclose(sparse_kernel.energy(states), dense_kernel.energy(states))
    assert torch.allclose(
        sparse_kernel.local_fields(states), dense_kernel.local_fields(states), atol=1e-5
    )


def test_sparse_kernel_gibbs_marginal_matches_exact():
    torch.manual_seed(1)
    n_a, n_b = 2, 2
    edge_a = torch.tensor([0, 0, 1, 1])
    edge_b = torch.tensor([0, 1, 0, 1])
    weights = torch.tensor([0.8, -0.5, 0.3, 0.9])
    bias = torch.tensor([0.2, -0.4, 0.1, 0.6])
    kernel = SparseBipartiteGibbsKernel(n_a, n_b, edge_a, edge_b, weights, bias)
    states, _, probs = _exact_probs(kernel)
    exact = (states[:, :n_a].sum(-1) * probs).sum().item()

    generator = torch.Generator().manual_seed(11)
    init = torch.bernoulli(torch.full((6000, n_a + n_b), 0.5), generator=generator)
    samples = gibbs_sample(kernel, init, num_sweeps=30, generator=generator)
    assert abs(samples[:, :n_a].sum(-1).mean().item() - exact) < 0.04

    # coupled unbiased estimate with the sparse kernel
    x0 = torch.bernoulli(torch.full((300, n_a + n_b), 0.5), generator=generator)
    y0 = torch.bernoulli(torch.full((300, n_a + n_b), 0.5), generator=generator)
    res = coupled_unbiased_estimate(
        kernel, x0, y0, lambda s: s[:, :n_a].sum(-1),
        max_sweeps=2000, generator=generator,
    )
    assert bool(res.converged.all())
    assert abs(res.statistic_mean.item() - exact) < 5 * res.statistic_stderr.item()


def test_effective_temperature_recovers_beta():
    torch.manual_seed(2)
    bm = BoltzmannMachine(
        5,
        quadratic_coef=0.5 * torch.randn(5, 5),
        linear_bias=0.2 * torch.randn(5),
        device="cpu",
    )
    kernel = as_gibbs_kernel(bm)
    beta_true = 1.4
    states, _, probs = _exact_probs(kernel, beta=beta_true)
    index = torch.multinomial(probs, num_samples=4000, replacement=True,
                              generator=torch.Generator().manual_seed(3))
    samples = states[index]
    beta_hat, se = estimate_effective_temperature(samples, kernel)
    assert abs(beta_hat - beta_true) < 4 * se
    assert se > 0


def test_lsb_sampler_shapes_and_energy():
    torch.manual_seed(4)
    n = 8
    W = torch.zeros(n, n)
    W.fill_diagonal_(0.0)
    off = torch.ones(n, n) - torch.eye(n)
    W = 0.15 * off
    b = torch.ones(n)
    lsb = LangevinSimulatedBifurcation(
        W, b, sigma=0.05, step_size=1.0, num_steps=100, seed=5
    )
    samples = lsb.sample(64)
    assert samples.shape == (64, n)
    assert bool(((samples == 0) | (samples == 1)).all())
    energy = -(samples * b).sum(-1) - 0.5 * ((samples @ W) * samples).sum(-1)
    ground = -b.sum() - 0.5 * (torch.ones(n) @ W * torch.ones(n)).sum()
    assert float(energy.min()) <= float(ground) + 0.2


def test_trajectory_tempering_shapes_and_reproducibility():
    torch.manual_seed(6)
    bm = BoltzmannMachine(
        4,
        quadratic_coef=torch.randn(4, 4),
        linear_bias=torch.randn(4),
        device="cpu",
    )
    kernels = [as_gibbs_kernel(bm, beta=beta) for beta in (0.25, 0.5, 1.0)]
    tt = TrajectoryTempering(kernels, seed=7)
    init = torch.bernoulli(torch.full((3, 8, 4), 0.5), generator=torch.Generator().manual_seed(8))
    states, acceptance = tt.run(init, num_sweeps=30, swap_every=2)
    assert states.shape == (3, 8, 4)
    assert acceptance.shape == (2,)
    assert bool((acceptance >= 0).all()) and bool((acceptance <= 1).all())
    tt2 = TrajectoryTempering(kernels, seed=7)
    states2, acceptance2 = tt2.run(init, num_sweeps=30, swap_every=2)
    assert torch.equal(states, states2)
    assert torch.equal(acceptance, acceptance2)


def test_effective_temperature_for_rbm_samples():
    torch.manual_seed(9)
    rbm = RestrictedBoltzmannMachine(
        3, 2, quadratic_coef=0.8 * torch.randn(3, 2), linear_bias=torch.randn(5),
        device="cpu",
    )
    kernel = as_gibbs_kernel(rbm)
    states, _, probs = _exact_probs(kernel)
    index = torch.multinomial(probs, num_samples=4000, replacement=True,
                              generator=torch.Generator().manual_seed(10))
    beta_hat, se = estimate_effective_temperature(states[index], kernel)
    assert abs(beta_hat - 1.0) < 4 * se
