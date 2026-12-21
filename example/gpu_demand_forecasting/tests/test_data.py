"""Offline tests for data partitioning, condition features, and target curves."""
from __future__ import annotations

import unittest

import numpy as np

from gpu_forecasting import data
from gpu_forecasting.data import (
    DataError,
    build_condition,
    build_origin_bundle,
    build_target_curve,
    oracle_support,
)


class DataTest(unittest.TestCase):
    def test_condition_dimension_and_tail_order(self):
        rng = np.random.default_rng(11)
        n, W, h = 8, 2, 3
        target = rng.random((n, 6))
        sg = rng.random((n, 6))
        sc = rng.random((n, 6))
        ac = rng.random((n, 6))
        cal = rng.random((n, 5))
        cond = build_condition(h, target, sg, sc, ac, cal, W)
        self.assertEqual(cond.shape, (18 * W + 11,))
        # The tail is, in order, 6 active GCUs for the current hour and 5 calendar features.
        self.assertTrue(np.array_equal(cond[-11:-5], ac[h]))
        self.assertTrue(np.array_equal(cond[-5:], cal[h]))
        # Historical window is expanded by hour: 6 channels each for submitted GCU, submitted count, and target demand.
        self.assertTrue(np.array_equal(cond[: 6 * W], sg[h - W + 1:h + 1].ravel()))

    def test_condition_rejects_short_window(self):
        with self.assertRaises(DataError):
            build_condition(0, np.zeros((2, 6)), np.zeros((2, 6)),
                            np.zeros((2, 6)), np.zeros((2, 6)), np.zeros((2, 5)), 2)

    def test_target_curve_hp_gcu_peak(self):
        jobs = [
            {"job_type": "HP", "gpu_model": "A10", "gpu_request": 2,
             "worker_num": 4, "submit_time": 0.0, "duration": 3600.0},
            {"job_type": "HP", "gpu_model": "A10", "gpu_request": 1,
             "worker_num": 2, "submit_time": 0.0, "duration": 1800.0},
            {"job_type": "HP", "gpu_model": "A10", "gpu_request": 8,
             "worker_num": 8, "submit_time": 3600.0, "duration": 3600.0},
        ]
        y, n_hours = build_target_curve(jobs, bin_seconds=3600)
        self.assertEqual((y.shape, n_hours), ((1, 6), 1))
        self.assertAlmostEqual(float(y[0, 0]), 10.0)

    def test_origin_bundle_shapes_and_anchor(self):
        rng = np.random.default_rng(20261211)
        conditions = rng.random((5, 47))
        curve = rng.random((12, 6)) * 100.0
        bundle = build_origin_bundle(
            "A10-P01", np.arange(3, 8), conditions, curve
        )
        self.assertEqual(bundle.origins.shape, (5,))
        self.assertEqual(bundle.targets.shape, (5, 4))
        self.assertEqual(bundle.anchors.shape, (5,))
        self.assertTrue(np.array_equal(bundle.anchors, curve[3:8, 0]))
        self.assertEqual(bundle.identity["condition_dim"], 47)

    def test_oracle_support(self):
        residual = np.arange(40, dtype=np.float64).reshape(10, 4) - 20.0
        support = oracle_support(residual, 0)
        self.assertEqual(support["n"], 10)
        self.assertEqual(support["min"], -20.0)
        self.assertEqual(support["max"], 16.0)

    def test_condition_rejects_mismatched_lengths_and_nonfinite(self):
        with self.assertRaises(DataError):
            build_condition(2, np.zeros((4, 6)), np.zeros((3, 6)),
                            np.zeros((4, 6)), np.zeros((4, 6)), np.zeros((4, 5)), 2)
        bad = np.zeros((4, 6)); bad[2, 3] = np.nan
        with self.assertRaises(DataError):
            build_condition(2, bad, np.zeros((4, 6)), np.zeros((4, 6)),
                            np.zeros((4, 6)), np.zeros((4, 5)), 2)

    def test_frozen_anchor_rejects_out_of_range_origins(self):
        curve = np.ones((4, 6))
        with self.assertRaises(DataError):
            data.build_frozen_anchors(
                "A10-P01", "validation", [10], curve, None, None,
            )


if __name__ == "__main__":
    unittest.main()
