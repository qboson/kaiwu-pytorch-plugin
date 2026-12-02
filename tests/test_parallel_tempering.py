# -*- coding: utf-8 -*-
"""Unit tests for ParallelTemperingSampler and Boltzmann machine integration."""

import itertools
import os
import sys
import unittest

import numpy as np
import torch

src_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../src"))
sys.path.insert(0, src_root)

import kaiwu

# Prepend local src so new modules are always resolved from local workspace
kaiwu.__path__ = [os.path.join(src_root, "kaiwu")] + list(kaiwu.__path__)

for module_name in list(sys.modules):
    if module_name == "kaiwu.torch_plugin" or module_name.startswith(
        "kaiwu.torch_plugin."
    ):
        del sys.modules[module_name]
if hasattr(kaiwu, "torch_plugin"):
    delattr(kaiwu, "torch_plugin")

from kaiwu.torch_plugin.full_boltzmann_machine import BoltzmannMachine
from kaiwu.torch_plugin.gbrbm import GaussianBernoulliRestrictedBoltzmannMachine
from kaiwu.torch_plugin.parallel_tempering import ParallelTemperingSampler
from kaiwu.torch_plugin.restricted_boltzmann_machine import (
    RestrictedBoltzmannMachine,
)


class TestParallelTemperingSampler(unittest.TestCase):
    """Verify exact Boltzmann sampling statistics and KPP model compatibility."""

    def test_rbm_empirical_distribution_matches_exact_boltzmann(self):
        """Samples from rbm.sample(pt) should match exact joint P(v, h) in TV distance."""
        torch.manual_seed(123)
        w = torch.tensor([[0.6, -0.5], [-0.4, 0.7], [0.5, 0.3]], dtype=torch.float32)
        b = torch.tensor([0.2, -0.3, 0.1, -0.2, 0.4], dtype=torch.float32)
        rbm = RestrictedBoltzmannMachine(
            num_visible=3,
            num_hidden=2,
            quadratic_coef=w,
            linear_bias=b,
            device=torch.device("cpu"),
        )

        # Compute exact joint probability distribution over all 2^5 = 32 states
        all_states = torch.tensor(
            list(itertools.product([0.0, 1.0], repeat=5)), dtype=torch.float32
        )
        with torch.no_grad():
            energies = rbm(all_states).to(torch.float64)
            log_probs = -energies - torch.logsumexp(-energies, dim=0)
            exact_probs = torch.exp(log_probs).numpy()

        sampler = ParallelTemperingSampler(
            num_samples=4000,
            num_replicas=6,
            beta_min=0.15,
            target_beta=1.0,
            burn_in=100,
            sweeps_per_sample=2,
            seed=42,
        )
        samples = rbm.sample(sampler).cpu().numpy()

        self.assertEqual(samples.shape, (4000, 5))
        self.assertTrue(np.all(np.isin(samples, [0.0, 1.0])))
        self.assertGreater(sampler.last_swap_acceptance_rate, 0.1)

        # Map binary vectors to integer indices in [0, 31]
        powers = np.array([16, 8, 4, 2, 1], dtype=np.int64)
        indices = (samples.astype(np.int64) * powers).sum(axis=1)
        counts = np.bincount(indices, minlength=32)
        empirical_probs = counts / counts.sum()

        tv_distance = 0.5 * np.abs(empirical_probs - exact_probs).sum()
        self.assertLess(tv_distance, 0.04)

    def test_integration_with_rbm_bm_and_gbrbm_and_training_step(self):
        """Sampler should work seamlessly across RBM, BM, GBRBM, and backprop."""
        sampler = ParallelTemperingSampler(
            num_samples=16,
            num_replicas=4,
            burn_in=10,
            sweeps_per_sample=1,
            seed=7,
        )

        # 1. RBM + objective backward step
        rbm = RestrictedBoltzmannMachine(
            num_visible=4, num_hidden=3, device=torch.device("cpu")
        )
        pos = rbm.get_hidden(torch.randint(0, 2, (8, 4)).float())
        neg = rbm.sample(sampler)
        self.assertEqual(neg.shape, (16, 7))
        loss = rbm.objective(pos, neg)
        loss.backward()
        self.assertIsNotNone(rbm.quadratic_coef.grad)

        # 2. Fully-connected BoltzmannMachine
        bm = BoltzmannMachine(num_nodes=5, device=torch.device("cpu"))
        bm_samples = bm.sample(sampler)
        self.assertEqual(bm_samples.shape, (16, 5))

        # 3. Gaussian-Bernoulli RBM
        gbrbm = GaussianBernoulliRestrictedBoltzmannMachine(
            num_visible=4, num_hidden=3, device=torch.device("cpu")
        )
        gbrbm_samples = gbrbm.sample(sampler)
        self.assertEqual(gbrbm_samples.shape, (16, 7))
        self.assertTrue(torch.all(torch.isfinite(gbrbm_samples)))

    def test_custom_betas_and_single_replica_mode(self):
        """Custom beta ladders and single-replica Gibbs mode should run cleanly."""
        mat = np.array([[0.0, 0.5, -0.2], [0.5, 0.0, 0.3], [-0.2, 0.3, 0.0]])

        pt_custom = ParallelTemperingSampler(
            num_samples=10, betas=[0.2, 0.5, 1.0], burn_in=5, seed=0
        )
        sol_custom = pt_custom.solve(mat)
        self.assertEqual(sol_custom.shape, (10, 3))
        self.assertTrue(np.all(np.isin(sol_custom, [-1.0, 1.0])))

        pt_single = ParallelTemperingSampler(
            num_samples=10, num_replicas=1, burn_in=5, seed=0
        )
        sol_single = pt_single.solve(mat)
        self.assertEqual(sol_single.shape, (10, 3))
        self.assertEqual(pt_single.last_swap_acceptance_rate, 0.0)

    def test_validation_errors(self):
        """Invalid sampler settings or non-square matrices should raise ValueError."""
        with self.assertRaises(ValueError):
            ParallelTemperingSampler(num_samples=0)
        with self.assertRaises(ValueError):
            ParallelTemperingSampler(num_replicas=0)
        with self.assertRaises(ValueError):
            ParallelTemperingSampler(beta_min=1.0, target_beta=1.0, num_replicas=4)
        with self.assertRaises(ValueError):
            ParallelTemperingSampler(betas=[0.5, 0.3, 1.0])
        with self.assertRaises(ValueError):
            ParallelTemperingSampler(burn_in=-1)
        with self.assertRaises(ValueError):
            ParallelTemperingSampler(sweeps_per_sample=0)

        sampler = ParallelTemperingSampler(num_samples=4, num_replicas=2, burn_in=1)
        with self.assertRaises(ValueError):
            sampler.solve(np.zeros((2, 3)))


if __name__ == "__main__":
    unittest.main()