# -*- coding: utf-8 -*-
"""Unit tests for Persistent Contrastive Divergence (PCD / Fast PCD)."""

import itertools
import os
import sys
import unittest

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

from kaiwu.torch_plugin.gbrbm import GaussianBernoulliRestrictedBoltzmannMachine
from kaiwu.torch_plugin.pcd import PCDConfig, PersistentContrastiveDivergence
from kaiwu.torch_plugin.restricted_boltzmann_machine import (
    RestrictedBoltzmannMachine,
)


def _exact_rbm_mean_log_likelihood(
    rbm: RestrictedBoltzmannMachine,
    data: torch.Tensor,
) -> float:
    """Compute exact mean log P(v) for a small binary RBM."""
    all_v = torch.tensor(
        list(itertools.product([0.0, 1.0], repeat=rbm.num_visible)),
        dtype=torch.float32,
        device=rbm.device,
    )
    with torch.no_grad():
        w = rbm.quadratic_coef.to(torch.float64)
        bv = rbm.visible_bias.to(torch.float64)
        bh = rbm.hidden_bias.to(torch.float64)

        def neg_fe(v_mat: torch.Tensor) -> torch.Tensor:
            v64 = v_mat.to(torch.float64)
            return v64 @ bv + torch.nn.functional.softplus(v64 @ w + bh).sum(dim=-1)

        log_z = torch.logsumexp(neg_fe(all_v), dim=0)
        mean_ll = (neg_fe(data) - log_z).mean()
        return float(mean_ll.item())


class TestPersistentContrastiveDivergence(unittest.TestCase):
    """Verify PCD and Fast PCD convergence on binary RBM and continuous GBRBM."""

    def _make_bimodal_binary_data(self) -> torch.Tensor:
        patterns = torch.tensor(
            [
                [1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            ],
            dtype=torch.float32,
        )
        return patterns.repeat(32, 1)

    def test_pcd_improves_exact_log_likelihood_on_rbm(self):
        """PCD training should substantially increase exact RBM log-likelihood."""
        torch.manual_seed(0)
        data = self._make_bimodal_binary_data()
        rbm = RestrictedBoltzmannMachine(
            num_visible=6, num_hidden=4, device=torch.device("cpu")
        )
        ll_before = _exact_rbm_mean_log_likelihood(rbm, data)

        pcd = PersistentContrastiveDivergence(
            rbm,
            PCDConfig(num_particles=64, k_steps=2, seed=42),
        )
        opt = torch.optim.Adam(rbm.parameters(), lr=0.03)

        for _ in range(80):
            opt.zero_grad()
            loss = pcd.step_loss(data)
            loss.backward()
            opt.step()

        ll_after = _exact_rbm_mean_log_likelihood(rbm, data)
        self.assertEqual(pcd.step_count, 80)
        self.assertGreater(ll_after, ll_before + 1.5)

    def test_fast_pcd_updates_fast_weights_and_converges(self):
        """Fast PCD should populate fast weights and improve exact log-likelihood."""
        torch.manual_seed(1)
        data = self._make_bimodal_binary_data()
        rbm = RestrictedBoltzmannMachine(
            num_visible=6, num_hidden=4, device=torch.device("cpu")
        )
        ll_before = _exact_rbm_mean_log_likelihood(rbm, data)

        fpcd = PersistentContrastiveDivergence(
            rbm,
            PCDConfig(
                num_particles=64,
                k_steps=2,
                fast_lr=0.01,
                fast_decay=0.9,
                seed=7,
            ),
        )
        opt = torch.optim.Adam(rbm.parameters(), lr=0.03)

        with self.assertRaises(RuntimeError):
            fpcd.update_fast_weights()

        for _ in range(80):
            opt.zero_grad()
            loss = fpcd.step_loss(data)
            loss.backward()
            fpcd.update_fast_weights()
            opt.step()

        ll_after = _exact_rbm_mean_log_likelihood(rbm, data)
        self.assertIsNotNone(fpcd.fast_quadratic)
        self.assertGreater(float(fpcd.fast_quadratic.abs().sum().item()), 0.0)
        self.assertGreater(ll_after, ll_before + 1.5)

    def test_pcd_trains_continuous_gbrbm_and_reduces_mse(self):
        """PCD should train GBRBM on continuous data and lower reconstruction MSE."""
        torch.manual_seed(42)
        cluster_a = torch.randn(40, 4) * 0.25 + torch.tensor([1.5, 1.5, -1.5, -1.5])
        cluster_b = torch.randn(40, 4) * 0.25 + torch.tensor([-1.5, -1.5, 1.5, 1.5])
        data = torch.cat([cluster_a, cluster_b], dim=0)

        gbrbm = GaussianBernoulliRestrictedBoltzmannMachine(
            num_visible=4,
            num_hidden=4,
            dtype=torch.float32,
            device=torch.device("cpu"),
        )

        def recon_mse() -> float:
            with torch.no_grad():
                h_prob = gbrbm.infer_from_gaussian(data, binarize=False)[:, 4:]
                v_rec = gbrbm.infer_from_bernoulli(h_prob, no_random=True)[:, :4]
                return float(torch.mean((data - v_rec) ** 2).item())

        mse_before = recon_mse()
        pcd = PersistentContrastiveDivergence(
            gbrbm,
            PCDConfig(num_particles=32, k_steps=2, seed=42),
        )
        opt = torch.optim.Adam(gbrbm.parameters(), lr=0.02)

        for _ in range(80):
            opt.zero_grad()
            loss = pcd.step_loss(data)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(gbrbm.parameters(), 5.0)
            opt.step()
            with torch.no_grad():
                gbrbm.log_var.clamp_(min=-2.0, max=2.0)

        mse_after = recon_mse()
        self.assertLess(mse_after, mse_before * 0.5)

    def test_reset_particles_and_validation_errors(self):
        """Custom initial particles and invalid parameters should behave properly."""
        rbm = RestrictedBoltzmannMachine(
            num_visible=3, num_hidden=2, device=torch.device("cpu")
        )
        pcd = PersistentContrastiveDivergence(
            rbm, PCDConfig(num_particles=4, k_steps=1, seed=0)
        )
        custom = torch.ones((4, 3))
        pcd.reset_particles(custom)
        torch.testing.assert_close(pcd.fantasy_visible, custom)

        with self.assertRaises(ValueError):
            pcd.reset_particles(torch.ones((2, 3)))
        with self.assertRaises(ValueError):
            pcd.sample_negative(k_steps=0)
        with self.assertRaises(TypeError):
            PersistentContrastiveDivergence(object())
        with self.assertRaises(ValueError):
            PersistentContrastiveDivergence(rbm, PCDConfig(num_particles=0))
        with self.assertRaises(ValueError):
            PersistentContrastiveDivergence(rbm, PCDConfig(k_steps=0))
        with self.assertRaises(ValueError):
            PersistentContrastiveDivergence(rbm, PCDConfig(fast_lr=-0.1))
        with self.assertRaises(ValueError):
            PersistentContrastiveDivergence(rbm, PCDConfig(fast_decay=1.0))

        gbrbm = GaussianBernoulliRestrictedBoltzmannMachine(
            num_visible=3, num_hidden=2, device=torch.device("cpu")
        )
        with self.assertRaises(ValueError):
            PersistentContrastiveDivergence(gbrbm, PCDConfig(fast_lr=0.1))


if __name__ == "__main__":
    unittest.main()