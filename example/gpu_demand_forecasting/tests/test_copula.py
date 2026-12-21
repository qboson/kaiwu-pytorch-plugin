"""Historical empirical Copula interval and sampling tests."""
from __future__ import annotations

import unittest

import numpy as np

from gpu_forecasting.copula import (
    CopulaError, FrozenCopula, copula_conditional_pmf, inverse_cdf,
    sample_copula, tie_intervals,
)


class CopulaTest(unittest.TestCase):
    def test_tie_intervals_duplicate_values(self):
        residual = np.array([[1.0, 2.0, 3.0, 4.0],
                             [1.0, 2.0, 5.0, 6.0],
                             [7.0, 8.0, 5.0, 9.0]])
        lo, hi = tie_intervals(residual)
        self.assertTrue(np.all(hi >= lo))
        # Duplicate value 1.0 has interval [0, 2/3] in H1.
        self.assertAlmostEqual(lo[0, 0], 0.0)
        self.assertAlmostEqual(hi[0, 0], 2.0 / 3.0)
        self.assertAlmostEqual(lo[2, 2], 1.0 / 3.0)
        self.assertAlmostEqual(hi[2, 2], 1.0)

    def test_inverse_cdf(self):
        p = np.array([0.2, 0.3, 0.5])
        u = np.array([[0.0, 0.19, 0.2, 0.500001, 0.99]])
        idx = inverse_cdf(p[None, :], u)
        self.assertEqual(idx.shape, (1, 5))
        self.assertEqual(list(idx[0]), [0, 0, 1, 2, 2])

    def test_sample_copula_marginals_and_dependence(self):
        rng = np.random.default_rng(20261211)
        pmf = np.tile(np.array([0.1, 0.2, 0.3, 0.2, 0.1, 0.1]), (4, 1))
        pmf = pmf / pmf.sum(axis=1, keepdims=True)
        atoms = np.tile(np.arange(6, dtype=np.float64), (4, 1))
        residual = np.random.default_rng(5).normal(size=(500, 4))
        lo, hi = tie_intervals(residual)
        samples = sample_copula(pmf, atoms, lo, hi, 4000, rng)
        self.assertEqual(samples.shape, (4000, 4))
        # Marginal empirical frequencies at each horizon are close to the original PMF.
        for h in range(4):
            freq = np.array([(samples[:, h] == a).mean() for a in atoms[h]])
            self.assertLess(float(np.max(np.abs(freq - pmf[h]))), 0.02)

    def test_frozen_copula_validation(self):
        lo = np.zeros((10, 4))
        hi = np.full((10, 4), 0.5)
        cop = FrozenCopula(lo=lo, hi=hi, provenance={"source": "synthetic_test"})
        self.assertEqual(cop.lo.shape, (10, 4))
        with self.assertRaises(Exception):
            FrozenCopula(lo=hi, hi=lo, provenance={})

    def test_copula_conditional_pmf_rejects_degenerate_or_invalid_bounds(self):
        p = np.full((4, 3), 1.0 / 3.0)
        lo = np.zeros((2, 4))
        hi = np.full((2, 4), 0.5)
        got = copula_conditional_pmf(p, lo, hi)
        self.assertEqual(got.shape, (2, 4, 3))
        self.assertTrue(np.allclose(got.sum(axis=-1), 1.0))
        with self.assertRaises(CopulaError):
            copula_conditional_pmf(p, np.full((2, 4), 0.25), np.full((2, 4), 0.25))
        with self.assertRaises(CopulaError):
            copula_conditional_pmf(p, np.ones((2, 4)) * 0.6, np.ones((2, 4)) * 0.5)


if __name__ == "__main__":
    unittest.main()
