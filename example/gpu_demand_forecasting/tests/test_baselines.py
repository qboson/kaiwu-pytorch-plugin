"""Classical probabilistic baseline tests (Persistence / ETS)."""
from __future__ import annotations

import unittest

import numpy as np
from scipy.special import ndtri

from gpu_forecasting.baselines import ETSLaw, PersistenceLaw


class BaselineTest(unittest.TestCase):
    def test_persistence_pmf_mass_and_duplicates(self):
        rng = np.random.default_rng(7)
        residual = rng.normal(0.0, 10.0, size=(200, 4))
        law = PersistenceLaw(residual)
        atoms, pmf = law.pmf(anchor=50.0, horizon=0)
        self.assertAlmostEqual(float(pmf.sum()), 1.0, places=12)
        self.assertTrue(np.all(atoms >= 0.0))
        self.assertTrue(np.all(np.diff(atoms) > 0.0))
        samples = law.sample(anchor=50.0, n_samples=1000, rng=np.random.default_rng(8))
        self.assertEqual(samples.shape, (1000, 4))
        self.assertTrue(np.all(samples >= 0.0))

    def test_ets_identity_and_moments(self):
        law = ETSLaw(level=2.0, sigma=0.5)
        for tau in (0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99):
            q = law.quantile(tau)
            self.assertGreaterEqual(q, 0.0)
            self.assertTrue(0.0 <= float(law.cdf(q)) <= 1.0)
        self.assertGreater(law.quantile(0.9), law.quantile(0.5))
        self.assertGreater(law.quantile(0.5), law.quantile(0.1))
        self.assertTrue(np.isfinite(law.mean()))
        self.assertGreater(law.mean(), 0.0)

    def test_ets_cdf_quantile_consistency(self):
        law = ETSLaw(level=1.0, sigma=0.4)
        for tau in (0.1, 0.3, 0.5, 0.7, 0.9):
            q = law.quantile(tau)
            f = float(law.cdf(q))
            self.assertAlmostEqual(f, tau, places=6)

    def test_ets_zero_atom(self):
        law = ETSLaw(level=0.2, sigma=0.3)
        self.assertGreater(law.atom_at_zero(), 0.0)
        self.assertLess(law.atom_at_zero(), 0.5)
        self.assertEqual(law.support_lo, 0.0)
        self.assertEqual(float(law.cdf_lt(0.0)), 0.0)
        self.assertAlmostEqual(float(law.cdf(0.0)), law.atom_at_zero(), places=12)

    def test_ets_crps_finite_nonnegative(self):
        law = ETSLaw(level=1.0, sigma=0.4)
        for y in (0.0, 1.0, 5.0, 20.0):
            value = law.crps(y)
            self.assertTrue(np.isfinite(value))
            self.assertGreaterEqual(value, 0.0)

    def test_ets_crps_matches_numerical_quantile_integral(self):
        law = ETSLaw(level=1.5, sigma=0.5)
        y = 6.0
        grid = np.linspace(0.0, y + 25.0, 400000)
        cdf = law.cdf(grid)
        value = float(np.trapezoid(cdf ** 2, grid)) + float(
            np.trapezoid((1.0 - cdf) ** 2, grid)
        )
        # The two segments above double-cover the range; recompute using the standard CRPS integral formula.
        grid_lo = np.linspace(0.0, y, 200000)
        grid_hi = np.linspace(y, y + 25.0, 200000)
        value = float(np.trapezoid(law.cdf(grid_lo) ** 2, grid_lo)) + float(
            np.trapezoid((1.0 - law.cdf(grid_hi)) ** 2, grid_hi)
        )
        self.assertAlmostEqual(law.crps(y), value, delta=1e-4)


if __name__ == "__main__":
    unittest.main()
