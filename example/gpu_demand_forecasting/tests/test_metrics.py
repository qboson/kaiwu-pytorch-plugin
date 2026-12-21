"""Scoring metrics and composite index tests."""
from __future__ import annotations

import math
import unittest

import numpy as np

from gpu_forecasting.metrics import (
    aggregate_duplicate_atoms,
    composite_index,
    crps_pmf,
    empirical_pmf,
    interval_score,
    joint_scores_two_groups,
    pmf_metrics,
    pmf_quantile,
)


class MetricsTest(unittest.TestCase):
    def test_crps_known_two_point(self):
        pmf = np.array([0.5, 0.5])
        atoms = np.array([0.0, 10.0])
        self.assertAlmostEqual(crps_pmf(pmf, atoms, 0.0), 2.5, places=12)
        self.assertAlmostEqual(crps_pmf(pmf, atoms, 10.0), 2.5, places=12)
        self.assertAlmostEqual(crps_pmf(pmf, atoms, 5.0), 2.5, places=12)

    def test_crps_zero_for_deterministic_hit(self):
        pmf = np.array([0.0, 1.0, 0.0])
        atoms = np.array([0.0, 5.0, 10.0])
        self.assertAlmostEqual(crps_pmf(pmf, atoms, 5.0), 0.0)

    def test_quantile_and_metrics(self):
        pmf = np.array([0.1, 0.4, 0.5])
        atoms = np.array([0.0, 10.0, 20.0])
        self.assertEqual(pmf_quantile(pmf, atoms, 0.5), 10.0)
        m = pmf_metrics(pmf, atoms, 12.0)
        self.assertAlmostEqual(m["q50"], 10.0)
        self.assertAlmostEqual(m["mean"], 14.0)
        self.assertAlmostEqual(m["mae"], 2.0)
        self.assertAlmostEqual(m["sse"], 4.0)
        self.assertTrue(0.0 <= m["picp80"] <= 1.0)
        self.assertGreaterEqual(m["coverage99_upper"], 0.0)

    def test_interval_score(self):
        # 80% interval [0,10], y=15, alpha=0.2 -> width 10 + 2/0.2*5 = 60.
        self.assertAlmostEqual(interval_score(0.0, 10.0, 15.0, 0.2), 60.0)

    def test_empirical_pmf_and_duplicates(self):
        atoms, pmf = empirical_pmf(np.array([1.0, 1.0, 2.0, 3.0]))
        self.assertTrue(np.array_equal(atoms, np.array([1.0, 2.0, 3.0])))
        self.assertTrue(np.allclose(pmf, np.array([0.5, 0.25, 0.25])))

    def test_composite_index_identity(self):
        m = {"crps": 10.0, "mae": 2.0, "rmse": 4.0, "is80": 5.0,
             "pinball90": 1.0, "pinball95": 1.0, "pinball99": 1.0}
        comp = composite_index(m, m)
        self.assertAlmostEqual(comp["D_m"], 1.0)
        self.assertAlmostEqual(comp["index_100_over_D"], 100.0)

    def test_composite_missing_denominator(self):
        m = {"crps": 1.0, "mae": 1.0, "rmse": 1.0, "is80": 1.0,
             "pinball90": 1.0, "pinball95": 1.0, "pinball99": 1.0}
        p = dict(m, is80=0.0)
        comp = composite_index(m, p)
        self.assertIsNone(comp["D_m"])
        self.assertIsNone(comp["dims"]["interval_is80"])

    def test_joint_scores_deterministic_shape(self):
        rng = np.random.default_rng(3)
        a = rng.normal(10.0, 2.0, size=(50, 4))
        b = rng.normal(10.0, 2.0, size=(50, 4))
        y = np.array([10.0, 11.0, 9.0, 12.0])
        out = joint_scores_two_groups(a, b, y, threshold=12.0)
        for key in ("ES", "VS", "max_CRPS", "sum_CRPS", "any_BS", "all_BS"):
            self.assertIn(key, out)
            self.assertTrue(np.isfinite(out[key]))


if __name__ == "__main__":
    unittest.main()
