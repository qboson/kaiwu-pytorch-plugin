"""Offline tests for positive/negative phase statistics, SGD updates, and short training."""
from __future__ import annotations

import unittest

import numpy as np

from gpu_forecasting.crbm import CRBM
from gpu_forecasting.training import (
    TrainingConfig,
    apply_update,
    assemble_grads,
    negative_stats_from_visible,
    positive_stats,
    train,
)


class TrainingTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(20261207)
        self.model = CRBM(
            quadratic_coef=rng.normal(0.0, 0.02, size=(28, 8)),
            visible_bias=np.zeros(28),
            hidden_bias=np.zeros(8),
            visible_condition_coef=rng.normal(0.0, 0.01, size=(28, 3)),
            hidden_condition_coef=rng.normal(0.0, 0.01, size=(8, 3)),
        )
        self.vis = (rng.random((32, 28)) < 0.5).astype(np.float64)
        self.cond = rng.normal(size=(32, 3))

    def test_positive_and_negative_stat_shapes(self):
        pos = positive_stats(self.model, self.vis, self.cond)
        neg = negative_stats_from_visible(self.model, self.vis, self.cond)
        self.assertEqual(pos["v_mean"].shape, neg["mu_v"].shape)
        self.assertEqual(pos["r_mean"].shape, neg["mu_h"].shape)
        for key in ("M_vh", "U_stat", "V_stat"):
            self.assertEqual(pos[key].shape, neg[key].shape)
        self.assertEqual(pos["M_vh"].shape, (28, 8))
        self.assertEqual(pos["U_stat"].shape, (28, 3))
        self.assertEqual(pos["V_stat"].shape, (8, 3))

    def test_assembled_grad_is_positive_minus_negative(self):
        pos = positive_stats(self.model, self.vis, self.cond)
        neg = negative_stats_from_visible(self.model, self.vis, self.cond)
        grads = assemble_grads(pos, neg)
        pairs = (
            ("quadratic_coef", "M_vh", "M_vh"),
            ("visible_bias", "v_mean", "mu_v"),
            ("hidden_bias", "r_mean", "mu_h"),
            ("visible_condition_coef", "U_stat", "U_stat"),
            ("hidden_condition_coef", "V_stat", "V_stat"),
        )
        for param, pos_key, neg_key in pairs:
            self.assertTrue(np.array_equal(grads[param], pos[pos_key] - neg[neg_key]))

    def test_apply_update_changes_parameters(self):
        before = self.model.quadratic_coef.copy()
        grads = {k: np.ones_like(getattr(self.model, k)) for k in (
            "quadratic_coef", "visible_bias", "hidden_bias",
            "visible_condition_coef", "hidden_condition_coef")}
        norm = apply_update(self.model, grads, lr=0.01)
        self.assertGreater(norm, 0.0)
        self.assertTrue(np.allclose(self.model.quadratic_coef, before + 0.01))

    def test_short_gibbs_training_is_finite(self):
        rng = np.random.default_rng(5)
        bits = (rng.random((64, 28)) < 0.5).astype(np.float64)
        cond = rng.normal(size=(64, 3))
        cfg = TrainingConfig(backend="gibbs", k=1, lr=0.005, batch_size=16, epochs=2, seed=42)
        _, history = train(self.model, bits, cond, config=cfg)
        self.assertEqual(history["n_steps"], 8)
        self.assertEqual(len(history["history"]), 2)
        for row in history["history"]:
            self.assertTrue(np.isfinite(row["loss_mean"]))
            self.assertTrue(np.isfinite(row["update_norm_mean"]))
            self.assertEqual(len(row["parameters_sha256"]), 64)

    def test_sa_training_requires_solver(self):
        cfg = TrainingConfig(backend="sa")
        with self.assertRaises(Exception):
            train(self.model, self.vis, self.cond, config=cfg)


if __name__ == "__main__":
    unittest.main()
