# -*- coding: utf-8 -*-
"""Unit tests for Naive Mean-Field and TAP variational inference."""

import itertools
import os
import sys
import unittest

import torch
import torch.nn.functional as F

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

from kaiwu.torch_plugin.mean_field import (
    MeanFieldResult,
    naive_mean_field,
    tap_inference,
    tap_loss,
)
from kaiwu.torch_plugin.restricted_boltzmann_machine import (
    RestrictedBoltzmannMachine,
)


def _exact_log_z_and_ll(
    rbm: RestrictedBoltzmannMachine,
    data: torch.Tensor | None = None,
) -> tuple[float, float | None]:
    """Exact log Z (and optional mean log-likelihood) via full enumeration."""
    all_v = torch.tensor(
        list(itertools.product([0.0, 1.0], repeat=rbm.num_visible)),
        dtype=torch.float64,
        device=rbm.device,
    )
    with torch.no_grad():
        w = rbm.quadratic_coef.to(torch.float64)
        bv = rbm.visible_bias.to(torch.float64)
        bh = rbm.hidden_bias.to(torch.float64)

        def neg_fe(v_mat: torch.Tensor) -> torch.Tensor:
            return v_mat @ bv + F.softplus(v_mat @ w + bh).sum(dim=-1)

        log_z = float(torch.logsumexp(neg_fe(all_v), dim=0).item())
        if data is None:
            return log_z, None
        mean_ll = float((neg_fe(data.to(torch.float64)) - log_z).mean().item())
        return log_z, mean_ll


class TestMeanFieldAndTAP(unittest.TestCase):
    """Verify Gibbs lower bound, zero-coupling exactness, TAP accuracy, and training."""

    def test_zero_coupling_is_exact_for_nmf_and_tap(self):
        """With W = 0, both NMF and TAP must match exact marginals and log Z."""
        bv = torch.tensor([0.5, -0.8, 0.2, 1.1])
        bh = torch.tensor([-0.4, 0.7, 0.0])
        rbm = RestrictedBoltzmannMachine(
            num_visible=4,
            num_hidden=3,
            quadratic_coef=torch.zeros(4, 3),
            linear_bias=torch.cat([bv, bh]),
            device=torch.device("cpu"),
        )
        exact_lz, _ = _exact_log_z_and_ll(rbm)

        nmf = naive_mean_field(rbm)
        tap = tap_inference(rbm)

        self.assertIsInstance(nmf, MeanFieldResult)
        self.assertTrue(nmf.converged)
        self.assertTrue(tap.converged)
        self.assertAlmostEqual(nmf.log_z, exact_lz, places=5)
        self.assertAlmostEqual(tap.log_z, exact_lz, places=5)
        torch.testing.assert_close(nmf.m_visible, torch.sigmoid(bv).to(torch.float64))
        torch.testing.assert_close(tap.m_hidden, torch.sigmoid(bh).to(torch.float64))

    def test_nmf_is_strict_lower_bound_and_tap_tightens_estimate(self):
        """NMF must satisfy log Z_MF <= log Z_exact and TAP should be closer."""
        torch.manual_seed(42)
        w = torch.randn(6, 5) * 0.45
        b = torch.randn(11) * 0.3
        rbm = RestrictedBoltzmannMachine(
            num_visible=6,
            num_hidden=5,
            quadratic_coef=w,
            linear_bias=b,
            device=torch.device("cpu"),
        )
        exact_lz, _ = _exact_log_z_and_ll(rbm)

        nmf = naive_mean_field(rbm, max_iters=300, damping=0.5, tol=1e-8)
        tap = tap_inference(rbm, max_iters=300, damping=0.5, tol=1e-8)

        self.assertTrue(nmf.converged)
        self.assertTrue(tap.converged)
        self.assertLessEqual(nmf.log_z, exact_lz + 1e-6)
        self.assertLess(abs(tap.log_z - exact_lz), abs(nmf.log_z - exact_lz))

    def test_deterministic_tap_training_improves_exact_log_likelihood(self):
        """Training an RBM with tap_loss should increase exact log-likelihood."""
        torch.manual_seed(0)
        patterns = torch.tensor(
            [
                [1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
                [1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            ],
            dtype=torch.float32,
        )
        data = patterns.repeat(16, 1)
        rbm = RestrictedBoltzmannMachine(
            num_visible=6, num_hidden=4, device=torch.device("cpu")
        )
        _, ll_before = _exact_log_z_and_ll(rbm, data)

        opt = torch.optim.Adam(rbm.parameters(), lr=0.03)
        for _ in range(60):
            opt.zero_grad()
            loss = tap_loss(rbm, data, max_iters=30, damping=0.5)
            loss.backward()
            opt.step()

        _, ll_after = _exact_log_z_and_ll(rbm, data)
        assert ll_before is not None and ll_after is not None
        self.assertGreater(ll_after, ll_before + 1.0)

    def test_validation_errors(self):
        """Invalid solver hyperparameters and init shapes should raise ValueError."""
        rbm = RestrictedBoltzmannMachine(
            num_visible=4, num_hidden=3, device=torch.device("cpu")
        )
        with self.assertRaises(ValueError):
            naive_mean_field(rbm, max_iters=0)
        with self.assertRaises(ValueError):
            naive_mean_field(rbm, damping=0.0)
        with self.assertRaises(ValueError):
            naive_mean_field(rbm, damping=1.5)
        with self.assertRaises(ValueError):
            tap_inference(rbm, tol=0.0)
        with self.assertRaises(ValueError):
            tap_inference(rbm, init_visible=torch.zeros(2))


if __name__ == "__main__":
    unittest.main()