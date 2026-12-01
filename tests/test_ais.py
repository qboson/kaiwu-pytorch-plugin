# -*- coding: utf-8 -*-
"""Unit tests for Annealed Importance Sampling (AIS) and exact log Z."""

import itertools
import math
import os
import sys
import unittest

import torch

src_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../src"))
sys.path.insert(0, src_root)

import kaiwu

# Extend namespace package __path__ so that local src is preferred
kaiwu.__path__ = [os.path.join(src_root, "kaiwu")] + list(kaiwu.__path__)

for module_name in list(sys.modules):
    if module_name == "kaiwu.torch_plugin" or module_name.startswith(
        "kaiwu.torch_plugin."
    ):
        del sys.modules[module_name]
if hasattr(kaiwu, "torch_plugin"):
    delattr(kaiwu, "torch_plugin")

from kaiwu.torch_plugin.ais import (
    AISResult,
    estimate_log_likelihood,
    estimate_log_z_ais,
    exact_log_z,
    free_energy,
)
from kaiwu.torch_plugin.restricted_boltzmann_machine import (
    RestrictedBoltzmannMachine,
)


def _brute_force_joint_log_z(rbm: RestrictedBoltzmannMachine) -> float:
    """Compute log Z directly from rbm.forward over all 2^(V+H) joint states."""
    all_states = torch.tensor(
        list(itertools.product([0.0, 1.0], repeat=rbm.num_nodes)),
        dtype=torch.float32,
        device=rbm.device,
    )
    with torch.no_grad():
        energies = rbm(all_states).to(torch.float64)
        return float(torch.logsumexp(-energies, dim=0).item())


class TestAISAndExactLogZ(unittest.TestCase):
    """Mathematical verification of free energy, exact log Z, and AIS."""

    def _make_rbm(self, num_visible: int, num_hidden: int, seed: int = 7):
        torch.manual_seed(seed)
        w = torch.randn(num_visible, num_hidden) * 0.6
        b = torch.randn(num_visible + num_hidden) * 0.4
        return RestrictedBoltzmannMachine(
            num_visible=num_visible,
            num_hidden=num_hidden,
            quadratic_coef=w,
            linear_bias=b,
            device=torch.device("cpu"),
        )

    def test_free_energy_matches_joint_marginalization(self):
        """free_energy(v) should equal -log sum_h exp(-E(v, h))."""
        rbm = self._make_rbm(num_visible=4, num_hidden=5, seed=1)
        visible = torch.tensor([[1.0, 0.0, 1.0, 1.0], [0.0, 1.0, 0.0, 0.0]])
        actual_fe = free_energy(rbm, visible)

        all_h = torch.tensor(
            list(itertools.product([0.0, 1.0], repeat=rbm.num_hidden)),
            dtype=torch.float32,
        )
        expected_fe = []
        with torch.no_grad():
            for row in visible:
                v_rep = row.unsqueeze(0).expand(len(all_h), -1)
                joint = torch.cat([v_rep, all_h], dim=1)
                energies = rbm(joint).to(torch.float64)
                expected_fe.append(-torch.logsumexp(-energies, dim=0))

        torch.testing.assert_close(
            actual_fe, torch.stack(expected_fe), atol=1e-5, rtol=1e-5
        )

    def test_exact_log_z_matches_brute_force_both_orientations(self):
        """exact_log_z should match brute-force joint sum for H <= V and V < H."""
        rbm_wide = self._make_rbm(num_visible=5, num_hidden=4, seed=2)
        rbm_tall = self._make_rbm(num_visible=4, num_hidden=5, seed=3)

        self.assertAlmostEqual(
            exact_log_z(rbm_wide, chunk_size=7),
            _brute_force_joint_log_z(rbm_wide),
            places=5,
        )
        self.assertAlmostEqual(
            exact_log_z(rbm_tall, chunk_size=7),
            _brute_force_joint_log_z(rbm_tall),
            places=5,
        )

    def test_ais_converges_to_exact_log_z_uniform_and_custom_base(self):
        """AIS should match exact_log_z closely with both uniform and custom bases."""
        rbm = self._make_rbm(num_visible=8, num_hidden=6, seed=11)
        true_log_z = exact_log_z(rbm)

        res_uniform = estimate_log_z_ais(
            rbm, num_chains=200, num_steps=400, seed=42
        )
        self.assertIsInstance(res_uniform, AISResult)
        self.assertEqual(res_uniform.log_weights.shape, (200,))
        self.assertGreater(res_uniform.ess, 1.0)
        self.assertLessEqual(res_uniform.log_z_lower, res_uniform.log_z)
        self.assertLessEqual(res_uniform.log_z, res_uniform.log_z_upper)
        self.assertAlmostEqual(res_uniform.log_z, true_log_z, delta=0.05)

        custom_bias = rbm.visible_bias.detach().clone()
        res_custom = estimate_log_z_ais(
            rbm,
            num_chains=200,
            num_steps=400,
            base_visible_bias=custom_bias,
            seed=42,
        )
        self.assertAlmostEqual(res_custom.log_z, true_log_z, delta=0.05)

    def test_estimate_log_likelihood_normalizes_to_one(self):
        """Exponentiated log-likelihoods over all 2^V visible states should sum to 1."""
        rbm = self._make_rbm(num_visible=6, num_hidden=5, seed=17)
        all_v = torch.tensor(
            list(itertools.product([0.0, 1.0], repeat=rbm.num_visible)),
            dtype=torch.float32,
        )

        exact_out = estimate_log_likelihood(rbm, all_v, log_z=exact_log_z(rbm))
        total_prob_exact = float(
            torch.exp(exact_out["per_sample_log_likelihood"]).sum().item()
        )
        self.assertAlmostEqual(total_prob_exact, 1.0, places=5)
        self.assertIsNone(exact_out["ais_result"])

        ais_out = estimate_log_likelihood(
            rbm, all_v, num_chains=150, num_steps=300, seed=0
        )
        total_prob_ais = float(
            torch.exp(ais_out["per_sample_log_likelihood"]).sum().item()
        )
        self.assertAlmostEqual(total_prob_ais, 1.0, delta=0.05)
        self.assertIsNotNone(ais_out["ais_result"])

    def test_validation_errors(self):
        """Invalid dimensions, schedules, and parameters should raise ValueError."""
        rbm = self._make_rbm(num_visible=4, num_hidden=4, seed=5)

        with self.assertRaises(ValueError):
            exact_log_z(rbm, max_exact_dim=3)
        with self.assertRaises(ValueError):
            exact_log_z(rbm, chunk_size=0)
        with self.assertRaises(ValueError):
            estimate_log_z_ais(rbm, num_chains=0)
        with self.assertRaises(ValueError):
            estimate_log_z_ais(rbm, num_steps=1)
        with self.assertRaises(ValueError):
            estimate_log_z_ais(rbm, betas=torch.tensor([0.1, 1.0]))
        with self.assertRaises(ValueError):
            estimate_log_z_ais(rbm, betas=torch.tensor([0.0, 0.8, 0.5, 1.0]))
        with self.assertRaises(ValueError):
            estimate_log_z_ais(rbm, base_visible_bias=torch.zeros(2))


if __name__ == "__main__":
    unittest.main()