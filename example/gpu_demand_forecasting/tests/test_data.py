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


class TargetCurveDeviceLabelContractTest(unittest.TestCase):
    """Input-contract tests for raw CSV GPU labels, aliases and validation."""

    @staticmethod
    def _job(gpu_model, gpu_request=1, worker_num=1, submit_time=0.0,
             duration=3600.0, job_type="HP"):
        return {
            "job_type": job_type,
            "gpu_model": gpu_model,
            "gpu_request": gpu_request,
            "worker_num": worker_num,
            "submit_time": submit_time,
            "duration": duration,
        }

    @staticmethod
    def _one_hour_sentinel(gpu_model="A10"):
        # max(submit_time) == bin_seconds gives one hourly row in the frozen
        # time-axis convention; zero GCU keeps it scientifically inert.
        return TargetCurveDeviceLabelContractTest._job(
            gpu_model, gpu_request=0, worker_num=1, submit_time=3600.0,
            duration=1.0,
        )

    def test_actual_raw_csv_labels(self):
        raw_labels = (
            "A10", "A100-SXM4-80GB", "A800-SXM4-80GB",
            "GPU-series-1", "GPU-series-2", "H800",
        )
        jobs = [
            self._job(label, gpu_request=index + 1, worker_num=1,
                      submit_time=0.0, duration=3600.0)
            for index, label in enumerate(raw_labels)
        ] + [self._one_hour_sentinel()]
        y, n_hours = build_target_curve(jobs, bin_seconds=3600)
        self.assertEqual((y.shape, n_hours), ((1, 6), 1))
        self.assertTrue(np.array_equal(y[0], np.arange(1.0, 7.0)))

    def test_canonical_short_names(self):
        short_labels = ("A10", "A100", "A800", "GPU1", "GPU2", "H800")
        jobs = [
            self._job(label, gpu_request=10 + index, worker_num=1,
                      submit_time=0.0, duration=3600.0)
            for index, label in enumerate(short_labels)
        ] + [self._one_hour_sentinel()]
        y, n_hours = build_target_curve(jobs, bin_seconds=3600)
        self.assertEqual((y.shape, n_hours), ((1, 6), 1))
        self.assertTrue(np.array_equal(y[0], np.arange(10.0, 16.0)))

    def test_mixed_aliases_combine_into_same_stream(self):
        jobs = [
            self._job("A10", gpu_request=1),
            self._job("A100-SXM4-80GB", gpu_request=2),
            self._job("A100", gpu_request=3),
            self._job("A800-SXM4-80GB", gpu_request=4),
            self._job("A800", gpu_request=1),
            self._job("GPU-series-1", gpu_request=2),
            self._job("GPU1", gpu_request=3),
            self._job("GPU-series-2", gpu_request=4),
            self._job("GPU2", gpu_request=2),
            self._job("H800", gpu_request=7),
            self._one_hour_sentinel(),
        ]
        y, _ = build_target_curve(jobs, bin_seconds=3600)
        self.assertTrue(np.array_equal(y[0], np.array([1.0, 5.0, 5.0, 5.0, 6.0, 7.0])))

    def test_unsupported_device_label_is_rejected_not_dropped(self):
        jobs = [self._job("A100-UNKNOWN", gpu_request=0, worker_num=1)]
        with self.assertRaises(DataError) as ctx:
            build_target_curve(jobs, bin_seconds=3600)
        self.assertIn("A100-UNKNOWN", str(ctx.exception))
        self.assertIn("Unsupported gpu_model", str(ctx.exception))

    def test_zero_demand_partial_input_and_mapping_failure_are_distinct(self):
        zero_jobs = [
            self._job("A100-SXM4-80GB", gpu_request=0, worker_num=4),
            self._one_hour_sentinel(),
        ]
        y_zero, _ = build_target_curve(zero_jobs, bin_seconds=3600)
        self.assertEqual(y_zero.shape, (1, 6))
        self.assertEqual(float(y_zero.sum()), 0.0)

        partial_jobs = [
            self._job("GPU-series-1", gpu_request=3, worker_num=2),
            self._one_hour_sentinel(),
        ]
        y_partial, _ = build_target_curve(partial_jobs, bin_seconds=3600)
        self.assertEqual(y_partial.shape, (1, 6))
        self.assertTrue(np.array_equal(y_partial[0], np.array([0.0, 0.0, 0.0, 6.0, 0.0, 0.0])))

        bad_jobs = [self._job("GPU-series-9", gpu_request=0, worker_num=4)]
        with self.assertRaises(DataError):
            build_target_curve(bad_jobs, bin_seconds=3600)
        with self.assertRaises(DataError):
            build_target_curve([self._job(None, gpu_request=0, worker_num=1)], bin_seconds=3600)

    def test_six_gpu_order_peak_aggregation_and_hp_filtering(self):
        raw_labels = (
            "A10", "A100-SXM4-80GB", "A800-SXM4-80GB",
            "GPU-series-1", "GPU-series-2", "H800",
        )
        jobs = []
        for index, label in enumerate(raw_labels):
            jobs.append(self._job(label, gpu_request=index + 1, worker_num=1,
                                  submit_time=0.0, duration=7200.0))
        # A100: overlapping job raises the hour-0 peak from 2 to 12 only.
        jobs.append(self._job("A100-SXM4-80GB", gpu_request=10, worker_num=1,
                              submit_time=1800.0, duration=1800.0))
        # A800: Spot workload must not enter the HP target curve.
        jobs.append(self._job("A800-SXM4-80GB", gpu_request=100, worker_num=1,
                              submit_time=0.0, duration=7200.0, job_type="Spot"))
        # GPU1: job starts in hour 1 and raises that hour's peak from 4 to 9.
        jobs.append(self._job("GPU-series-1", gpu_request=5, worker_num=1,
                              submit_time=3600.0, duration=3600.0))
        # GPU2: half-hour overlap raises hour-0 peak from 5 to 8 only.
        jobs.append(self._job("GPU-series-2", gpu_request=3, worker_num=1,
                              submit_time=0.0, duration=1800.0))
        # H800 ends at 3600, leaving hour 1 at zero.
        jobs[5] = self._job("H800", gpu_request=7, worker_num=1,
                            submit_time=0.0, duration=3600.0)
        # Inert zero-GCU job at t=7200 fixes the two-hour axis convention.
        jobs.append(self._job("A10", gpu_request=0, worker_num=1,
                              submit_time=7200.0, duration=1.0))
        y, n_hours = build_target_curve(jobs, bin_seconds=3600)
        self.assertEqual((y.shape, n_hours), ((2, 6), 2))
        self.assertTrue(np.array_equal(y[0], np.array([1.0, 12.0, 3.0, 4.0, 8.0, 7.0])))
        self.assertTrue(np.array_equal(y[1], np.array([1.0, 2.0, 3.0, 9.0, 5.0, 0.0])))


if __name__ == "__main__":
    unittest.main()
