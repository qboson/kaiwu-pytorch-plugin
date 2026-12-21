"""QAC monotonicity, mass conservation, and endpoint tests."""
from __future__ import annotations

import unittest

import numpy as np

from gpu_forecasting.calibration import (
    QAC_NODES,
    calibrate_pmf,
    fit_raw_map,
    monotone_map,
    pit_interval,
)
from gpu_forecasting.metrics import aggregate_duplicate_atoms


class QACTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(20261207)
        n = 1308
        self.f_less = rng.uniform(0.0, 0.9, size=n)
        self.jump = rng.uniform(0.0, 0.1, size=n)
        self.jump = np.minimum(self.jump, 1.0 - self.f_less)

    def test_fit_endpoints_monotone_and_budget(self):
        fitted = fit_raw_map(self.f_less, self.jump, QAC_NODES, shrinkage=0.5, minimum_fit_pits=1000)
        values = np.asarray(fitted["values"])
        self.assertEqual(values[0], 0.0)
        self.assertEqual(values[-1], 1.0)
        self.assertTrue(np.all(np.diff(values) >= 0.0))
        self.assertEqual(fitted["n_nodes"], 11)
        self.assertEqual(fitted["n_free_parameters"], 9)
        self.assertEqual(fitted["shrinkage"], 0.5)
        self.assertEqual(fitted["pooled_horizons"], 4)
        self.assertFalse(fitted["node_search_performed"])
        self.assertFalse(fitted["shrinkage_search_performed"])

    def test_too_few_pits_rejected(self):
        with self.assertRaises(Exception):
            fit_raw_map(self.f_less[:100], self.jump[:100], minimum_fit_pits=1000)

    def test_calibrate_preserves_support_and_mass(self):
        fitted = fit_raw_map(self.f_less, self.jump)
        atoms = np.arange(10, dtype=np.float64)
        pmf = np.full(10, 0.1)
        a, q, diag = calibrate_pmf(pmf, atoms, values=fitted["values"])
        self.assertTrue(np.array_equal(a, atoms))
        self.assertAlmostEqual(float(q.sum()), 1.0, places=12)
        self.assertTrue(np.all(q >= 0.0))
        self.assertEqual(diag["n_new_atoms"], 0)
        self.assertTrue(diag["support_preserved"])

    def test_identity_map_returns_same_mass(self):
        atoms = np.arange(10, dtype=np.float64)
        pmf = np.full(10, 0.1)
        a, q, diag = calibrate_pmf(pmf, atoms, values=None)
        self.assertTrue(np.array_equal(a, atoms))
        self.assertTrue(np.allclose(q, pmf))
        self.assertTrue(diag["identity_map"])

    def test_duplicate_atoms_merged(self):
        atoms = np.array([0.0, 0.0, 1.0, 2.0])
        pmf = np.array([0.1, 0.2, 0.3, 0.4])
        a, p = aggregate_duplicate_atoms(pmf, atoms)
        self.assertTrue(np.array_equal(a, np.array([0.0, 1.0, 2.0])))
        self.assertAlmostEqual(float(p[0]), 0.3)
        self.assertAlmostEqual(float(p.sum()), 1.0)

    def test_pit_and_monotone_map(self):
        lo, hi, jump = pit_interval(np.array([0.2, 0.3, 0.5]), np.array([0.0, 1.0, 2.0]), 1.0)
        self.assertEqual((lo, hi), (0.2, 0.5))
        self.assertAlmostEqual(jump, 0.3)
        u = np.linspace(0.0, 1.0, 11)
        self.assertTrue(np.allclose(monotone_map(u), u))


if __name__ == "__main__":
    unittest.main()
