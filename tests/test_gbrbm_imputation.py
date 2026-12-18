# -*- coding: utf-8 -*-
"""Regression tests for the GBRBM continuous missing-value imputation example."""

import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = str(_REPO_ROOT / "src")
if _SRC_ROOT not in sys.path:
    sys.path.insert(0, _SRC_ROOT)

_MODULE_PATH = _REPO_ROOT / "example/gbrbm_imputation/imputation.py"
_SPEC = importlib.util.spec_from_file_location("gbrbm_imputation_example", _MODULE_PATH)
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)


class TestGBRBMImputationExample(unittest.TestCase):
    """End-to-end and contract tests for example/gbrbm_imputation."""

    def test_generate_correlated_sensor_data_shapes_and_standardization(self):
        """Training split is standardized with zero mean and unit std."""
        train_a, test_a, mean_a, std_a = _MOD.generate_correlated_sensor_data(
            n_train=120, n_test=40, n_features=6, seed=7
        )
        train_b, test_b, _, _ = _MOD.generate_correlated_sensor_data(
            n_train=120, n_test=40, n_features=6, seed=7
        )
        self.assertEqual(train_a.shape, (120, 6))
        self.assertEqual(test_a.shape, (40, 6))
        self.assertEqual(mean_a.shape, (6,))
        self.assertEqual(std_a.shape, (6,))
        torch.testing.assert_close(train_a, train_b)
        torch.testing.assert_close(test_a, test_b)
        torch.testing.assert_close(
            train_a.mean(dim=0), torch.zeros(6), atol=1e-5, rtol=0.0
        )
        torch.testing.assert_close(
            train_a.std(dim=0, unbiased=False), torch.ones(6), atol=1e-4, rtol=0.0
        )

    def test_generate_data_rejects_invalid_arguments(self):
        """Invalid dimensions or noise scale raise ValueError."""
        with self.assertRaises(ValueError):
            _MOD.generate_correlated_sensor_data(n_train=0)
        with self.assertRaises(ValueError):
            _MOD.generate_correlated_sensor_data(n_features=1)
        with self.assertRaises(ValueError):
            _MOD.generate_correlated_sensor_data(noise_std=0.0)

    def test_apply_missing_mask_guarantees_partial_observation(self):
        """Every row keeps at least one observed and one missing coordinate."""
        data = torch.randn(30, 5)
        masked, mask = _MOD.apply_missing_mask(data, missing_rate=0.3, seed=11)

        self.assertEqual(masked.shape, data.shape)
        self.assertEqual(mask.shape, data.shape)
        self.assertEqual(mask.dtype, torch.bool)
        self.assertTrue(torch.all(mask.any(dim=1)))
        self.assertTrue(torch.all((~mask).any(dim=1)))
        torch.testing.assert_close(masked[~mask], data[~mask])
        self.assertTrue(torch.all(masked[mask] == 0.0))

    def test_apply_missing_mask_rejects_invalid_rate(self):
        """Missing rates outside (0, 1) are rejected."""
        data = torch.zeros(4, 4)
        for bad_rate in (0.0, 1.0, -0.1, 1.5):
            with self.assertRaises(ValueError):
                _MOD.apply_missing_mask(data, missing_rate=bad_rate)

    def test_local_metropolis_sampler_contract_and_energy_alignment(self):
        """LocalMetropolisIsingSampler returns +-1 spins aligned with positive couplings."""
        sampler = _MOD.LocalMetropolisIsingSampler(n_reads=16, n_sweeps=30, beta=2.0, seed=3)
        mat = np.ones((4, 4), dtype=np.float64) - np.eye(4, dtype=np.float64)
        spins = sampler.solve(mat)

        self.assertEqual(spins.shape, (16, 4))
        self.assertTrue(np.all(np.isin(spins, (-1.0, 1.0))))
        objectives = np.einsum("bi,ij,bj->b", spins, mat, spins)
        self.assertGreater(float(objectives.mean()), 6.0)

    def test_local_metropolis_sampler_rejects_bad_matrix(self):
        """Non-square or 1D Ising matrices raise ValueError."""
        sampler = _MOD.LocalMetropolisIsingSampler()
        with self.assertRaises(ValueError):
            sampler.solve(np.zeros((2, 3)))
        with self.assertRaises(ValueError):
            sampler.solve(np.zeros((1, 1)))

    def test_build_sampler_rejects_unknown_name(self):
        """Unsupported sampler names fail with ValueError."""
        with self.assertRaises(ValueError):
            _MOD.build_sampler("unknown")

    def test_impute_missing_values_preserves_observed_entries(self):
        """Clamped conditional inference never modifies observed coordinates."""
        train_data, test_data, _, _ = _MOD.generate_correlated_sensor_data(
            n_train=80, n_test=20, n_features=6, seed=5
        )
        model, history = _MOD.train_gbrbm(
            train_data, num_hidden=6, epochs=15, batch_size=32, seed=5
        )
        self.assertEqual(len(history), 15)
        self.assertTrue(all(np.isfinite(val) for val in history))

        masked, mask = _MOD.apply_missing_mask(test_data, missing_rate=0.3, seed=6)
        imputed = _MOD.impute_missing_values(model, masked, mask, n_steps=8)

        self.assertEqual(imputed.shape, test_data.shape)
        self.assertTrue(torch.isfinite(imputed).all())
        torch.testing.assert_close(imputed[~mask], masked[~mask])

    def test_end_to_end_gbrbm_beats_mean_imputation_baseline(self):
        """Trained GBRBM achieves strictly lower RMSE and MAE than mean imputation."""
        results = _MOD.run_experiment(
            n_train=300,
            n_test=100,
            n_features=8,
            num_hidden=8,
            missing_rate=0.25,
            epochs=40,
            sampler_name="local",
            seed=42,
        )
        for key, value in results.items():
            self.assertTrue(np.isfinite(value), f"{key} is not finite: {value}")
        self.assertLess(results["gbrbm_rmse"], results["baseline_rmse"] * 0.85)
        self.assertLess(results["gbrbm_mae"], results["baseline_mae"] * 0.85)


if __name__ == "__main__":
    unittest.main()
