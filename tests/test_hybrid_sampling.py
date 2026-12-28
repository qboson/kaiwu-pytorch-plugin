# -*- coding: utf-8 -*-
"""Tests for the hybrid sampling utilities."""

import itertools

import torch

from kaiwu.torch_plugin import BoltzmannMachine, RestrictedBoltzmannMachine
from kaiwu.torch_plugin.bm.hybrid_sampling import (
    DenseBitGibbsKernel,
    ParallelTempering,
    RBMBitGibbsKernel,
    as_gibbs_kernel,
    coupled_unbiased_estimate,
    gibbs_sample,
    proposal_states_from_solver,
)


def _enumerate_distribution(kernel):
    n = kernel.num_nodes
    states = torch.tensor(
        list(itertools.product([0.0, 1.0], repeat=n)), dtype=torch.float32
    )
    energies = kernel.energy(states)
    logits = -kernel.beta * energies
    probs = torch.softmax(logits, dim=0)
    return states, energies, probs


def _exact_expectation(kernel, statistic):
    states, _, probs = _enumerate_distribution(kernel)
    return (statistic(states) * probs).sum().item()


def _multimodal_bm():
    """Six-node ferromagnet with two symmetric modes (all-up / all-down)."""
    n = 6
    coupling = torch.ones(n, n) - torch.eye(n)
    # Scale so that beta * J = 1.5 -> strongly bimodal.
    return BoltzmannMachine(
        n,
        quadratic_coef=4.0 * 1.5 / n * coupling,
        linear_bias=torch.zeros(n),
        device="cpu",
    )


def test_kernel_energy_matches_model_energy():
    torch.manual_seed(0)
    bm = BoltzmannMachine(
        4,
        quadratic_coef=torch.randn(4, 4),
        linear_bias=torch.randn(4),
        device="cpu",
    )
    kernel = as_gibbs_kernel(bm)
    states = torch.randint(0, 2, (5, 4)).float()
    assert isinstance(kernel, DenseBitGibbsKernel)
    assert torch.allclose(kernel.energy(states), bm(states))

    rbm = RestrictedBoltzmannMachine(
        3,
        2,
        quadratic_coef=torch.randn(3, 2),
        linear_bias=torch.randn(5),
        device="cpu",
    )
    rbm_kernel = as_gibbs_kernel(rbm)
    states = torch.randint(0, 2, (5, 5)).float()
    assert isinstance(rbm_kernel, RBMBitGibbsKernel)
    assert torch.allclose(rbm_kernel.energy(states), rbm(states))


def test_coupled_sweep_keeps_coalesced_chains_equal():
    torch.manual_seed(1)
    bm = _multimodal_bm()
    kernel = as_gibbs_kernel(bm)
    states = torch.randint(0, 2, (16, 6)).float()
    generator = torch.Generator().manual_seed(11)
    x_new, y_new = kernel.coupled_sweep(states, states.clone(), generator)
    assert torch.equal(x_new, y_new)


def test_coupled_unbiased_estimate_matches_exact_dense():
    torch.manual_seed(2)
    bm = BoltzmannMachine(
        5,
        quadratic_coef=0.6 * torch.randn(5, 5),
        linear_bias=0.3 * torch.randn(5),
        device="cpu",
    )
    kernel = as_gibbs_kernel(bm)

    def statistic(states):
        return states.sum(dim=-1)

    exact = _exact_expectation(kernel, statistic)
    generator = torch.Generator().manual_seed(21)
    x0 = torch.bernoulli(torch.full((300, 5), 0.5), generator=generator)
    y0 = torch.bernoulli(torch.full((300, 5), 0.5), generator=generator)
    result = coupled_unbiased_estimate(
        kernel, x0, y0, statistic, max_sweeps=2000, generator=generator
    )
    assert bool(result.converged.all())
    assert abs(result.statistic_mean.item() - exact) < 5 * result.statistic_stderr.item()


def test_coupled_unbiased_estimate_matches_exact_rbm():
    torch.manual_seed(3)
    rbm = RestrictedBoltzmannMachine(
        3,
        2,
        quadratic_coef=0.7 * torch.randn(3, 2),
        linear_bias=0.4 * torch.randn(5),
        device="cpu",
    )
    kernel = as_gibbs_kernel(rbm)

    def statistic(states):
        return states[:, :3].sum(dim=-1)

    exact = _exact_expectation(kernel, statistic)
    generator = torch.Generator().manual_seed(31)
    x0 = torch.bernoulli(torch.full((300, 5), 0.5), generator=generator)
    y0 = torch.bernoulli(torch.full((300, 5), 0.5), generator=generator)
    result = coupled_unbiased_estimate(
        kernel, x0, y0, statistic, max_sweeps=2000, generator=generator
    )
    assert bool(result.converged.all())
    assert abs(result.statistic_mean.item() - exact) < 5 * result.statistic_stderr.item()


def test_warm_start_reduces_meeting_time_without_bias():
    n = 16
    coupling = torch.ones(n, n) - torch.eye(n)
    # biased ferromagnet: unique all-ones mode, strong correlations
    bm = BoltzmannMachine(
        n,
        quadratic_coef=3.0 / n * coupling,
        linear_bias=torch.ones(n),
        device="cpu",
    )
    kernel = as_gibbs_kernel(bm)

    def statistic(states):
        return states.sum(dim=-1)

    exact = _exact_expectation(kernel, statistic)

    generator = torch.Generator().manual_seed(41)
    # "Fast global proposal" (e.g. annealed SPQC readout): states close to the
    # dominant mode.  Cold start: independent Bernoulli(0.3) configurations.
    warm_x = torch.bernoulli(torch.full((300, n), 0.95), generator=generator)
    warm_y = torch.bernoulli(torch.full((300, n), 0.95), generator=generator)
    cold_x = torch.bernoulli(torch.full((300, n), 0.3), generator=generator)
    cold_y = torch.bernoulli(torch.full((300, n), 0.3), generator=generator)

    warm = coupled_unbiased_estimate(
        kernel, warm_x, warm_y, statistic, max_sweeps=2000,
        generator=torch.Generator().manual_seed(42),
    )
    cold = coupled_unbiased_estimate(
        kernel, cold_x, cold_y, statistic, max_sweeps=2000,
        generator=torch.Generator().manual_seed(42),
    )
    assert bool(warm.converged.all())
    assert bool(cold.converged.all())
    assert warm.meeting_times.float().mean() < cold.meeting_times.float().mean()
    # Both estimators are unbiased regardless of the starting distribution.
    assert abs(warm.statistic_mean.item() - exact) < 4 * warm.statistic_stderr.item()
    assert abs(cold.statistic_mean.item() - exact) < 4 * cold.statistic_stderr.item()


def test_gibbs_sample_converges_to_exact_marginal():
    bm = BoltzmannMachine(
        4,
        quadratic_coef=0.3 * torch.randn(4, 4),
        linear_bias=0.2 * torch.randn(4),
        device="cpu",
    )
    kernel = as_gibbs_kernel(bm)

    def statistic(states):
        return states.sum(dim=-1)

    exact = _exact_expectation(kernel, statistic)
    generator = torch.Generator().manual_seed(51)
    init = torch.bernoulli(torch.full((4000, 4), 0.5), generator=generator)
    samples = gibbs_sample(kernel, init, num_sweeps=60, generator=generator)
    assert abs(samples.sum(dim=-1).mean().item() - exact) < 0.06


def test_parallel_tempering_shapes_and_acceptance():
    torch.manual_seed(6)
    bm = BoltzmannMachine(
        4,
        quadratic_coef=torch.randn(4, 4),
        linear_bias=torch.randn(4),
        device="cpu",
    )
    betas = [0.25, 0.5, 1.0]
    kernels = [as_gibbs_kernel(bm, beta=beta) for beta in betas]
    pt = ParallelTempering(kernels, seed=7)
    init = torch.bernoulli(torch.full((3, 8, 4), 0.5))
    states, acceptance = pt.run(init, num_sweeps=40, swap_every=2)
    assert states.shape == (3, 8, 4)
    assert acceptance.shape == (2,)
    assert bool((acceptance >= 0).all()) and bool((acceptance <= 1).all())

    pt_repeat = ParallelTempering(kernels, seed=7)
    states_repeat, acceptance_repeat = pt_repeat.run(init, num_sweeps=40, swap_every=2)
    assert torch.equal(states, states_repeat)
    assert torch.equal(acceptance, acceptance_repeat)


def test_proposal_states_from_solver():
    class DummySolver:
        def __init__(self, spins):
            self.spins = spins
            self.last_matrix = None

        def solve(self, ising_matrix):
            self.last_matrix = ising_matrix
            return self.spins

    rbm = RestrictedBoltzmannMachine(3, 2, device="cpu")
    # Gauge spin is +1, so the output bits equal (spin + 1) / 2.
    spins = torch.tensor(
        [[1, -1, 1, -1, 1, 1], [-1, -1, -1, 1, 1, -1]], dtype=torch.float32
    ).numpy()
    solver = DummySolver(spins)
    bits = proposal_states_from_solver(rbm, solver)
    assert solver.last_matrix.shape == (6, 6)
    assert bits.shape == (2, 5)
    expected = (spins[:, :-1] * spins[:, [-1]] + 1) / 2
    assert torch.allclose(bits.cpu(), torch.tensor(expected, dtype=torch.float32))


def test_unbiased_estimate_for_point_mass_and_biased_common_proposal():
    """H stays unbiased for point-mass / biased common proposals mu.

    Only the *common* proposal distribution matters: SPQC/LSB outputs do not
    need to be calibrated.  Both chains must be i.i.d. draws from mu.
    """
    torch.manual_seed(7)
    n = 6
    W = 0.9 * torch.randn(n, n)
    W = 0.5 * (W + W.T)
    W.fill_diagonal_(0.0)
    b = 0.4 * torch.randn(n)
    bm = BoltzmannMachine(n, quadratic_coef=W, linear_bias=b, device="cpu")
    kernel = as_gibbs_kernel(bm)

    def statistic(states):
        return states.sum(dim=-1)

    exact = _exact_expectation(kernel, statistic)
    B = 4000
    proposals = {
        "point_zeros": torch.zeros(B, n),
        "point_ones": torch.ones(B, n),
        "biased_bernoulli_0.1": torch.bernoulli(
            torch.full((B, n), 0.1), generator=torch.Generator().manual_seed(3)
        ),
    }
    for name, states in proposals.items():
        means = []
        for seed in (1, 2, 3):
            res = coupled_unbiased_estimate(
                kernel, states.clone(), states.clone(), statistic,
                max_sweeps=300, generator=torch.Generator().manual_seed(seed),
            )
            assert bool(res.converged.all()), name
            means.append(res.statistic_mean.item())
        assert abs(sum(means) / len(means) - exact) < 0.15, (name, means, exact)
