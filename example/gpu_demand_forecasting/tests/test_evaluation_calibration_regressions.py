"""Evaluation and calibration mathematical-contract regression tests.

Covers:
* P99-only index uses only P99 ratio and preserves P90/P95/P99 upper dimension;
* Bootstrap replicate composite uses the main evaluation aggregation order;
* PIT exact atom, float-roundoff near coincidence, true non-atom, duplicates;
* unified validation/test demand anchor semantics.
"""
from __future__ import annotations

import math
import unittest

import numpy as np

from gpu_forecasting import data
from gpu_forecasting.encoding import construct_ddah
from gpu_forecasting.calibration import (
    QAC_NODES,
    calibrate_pmf,
    fit_raw_map,
    pit_interval,
)
from gpu_forecasting.evaluation import (
    BOOTSTRAP_SEED,
    PARTITION_INFO,
    bootstrap_entry,
    composite_rows,
    load_per_origin,
)
from gpu_forecasting.metrics import block_indices, composite_index


def _synthetic_per_origin(ratios_by_gpu=None):
    """Build a 6-GPU synthetic FULL_VALIDATION_658 per-origin dictionary.

    Each GPU has deterministic persistence CRPS and model metrics whose
    six-GPU ratios differ from one another so nonlinear aggregation order is
    observable.
    """
    from gpu_forecasting.evaluation import GPUS
    n = PARTITION_INFO["FULL_VALIDATION_658"]["n"]
    rng = np.random.default_rng(20261221)
    po = {}
    for gi, gpu in enumerate(GPUS):
        # Persistence metrics are heterogeneous across GPUs.
        base = 10.0 + 5.0 * gi
        pers = {
            "crps": np.full(n, base) + rng.normal(0, 0.2, size=n),
            "abs_y_sum": np.full(n, 40.0),
            "mae_sum": np.full(n, 8.0 + gi),
            "sse_sum": np.full(n, (12.0 + 2.0 * gi) ** 2),
            "is80_sum": np.full(n, 7.0 + gi),
            "pin90_sum": np.full(n, 2.0 + 0.2 * gi),
            "pin95_sum": np.full(n, 1.5 + 0.1 * gi),
            "pin99_sum": np.full(n, 1.0 + 0.1 * gi),
            "picp80_sum": np.zeros(n),
            "width80_sum": np.zeros(n),
            "coverage99_sum": np.zeros(n),
        }
        # Model ratios chosen per GPU so mean(100/D_gpu) != 100/mean(dims).
        if ratios_by_gpu is None:
            # Vary the P99 and total ratios strongly by GPU.
            crps_r = 0.70 + 0.08 * gi
            point_r = 1.40 - 0.05 * gi
            is_r = 1.20 - 0.03 * gi
            p90_r = 0.80 + 0.02 * gi
            p95_r = 0.90 + 0.01 * gi
            p99_r = 0.50 + 0.16 * gi
        else:
            crps_r, point_r, is_r, p90_r, p95_r, p99_r = ratios_by_gpu[gi]
        model = {
            "crps": pers["crps"] * crps_r,
            "abs_y_sum": pers["abs_y_sum"],
            "mae_sum": pers["mae_sum"] * point_r,
            # RMSE ratio = sqrt(sse_m/sse_p) = point_r as well by construction
            "sse_sum": pers["sse_sum"] * (point_r ** 2),
            "is80_sum": pers["is80_sum"] * is_r,
            "pin90_sum": pers["pin90_sum"] * p90_r,
            "pin95_sum": pers["pin95_sum"] * p95_r,
            "pin99_sum": pers["pin99_sum"] * p99_r,
            "picp80_sum": np.zeros(n),
            "width80_sum": np.zeros(n),
            "coverage99_sum": np.zeros(n),
        }
        po[("FULL_VALIDATION_658", gpu, "Persistence", "A")] = pers
        po[("FULL_VALIDATION_658", gpu, "Model", "A")] = model
        po[("FULL_VALIDATION_658", gpu, "Persistence", "B")] = pers
        po[("FULL_VALIDATION_658", gpu, "Model", "B")] = model
    return po


class P99IndexRegressionTest(unittest.TestCase):
    def test_p99_only_uses_p99_ratio_not_upper_dimension(self):
        ratios = [
            (1.0, 1.0, 1.0, 0.2, 0.8, 1.0),
            (1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
            (1.0, 1.0, 1.0, 1.5, 1.5, 1.0),
            (1.0, 1.0, 1.0, 0.5, 0.5, 1.0),
            (1.0, 1.0, 1.0, 1.2, 0.8, 1.0),
            (1.0, 1.0, 1.0, 0.9, 1.1, 1.0),
        ]
        po = _synthetic_per_origin(ratios)
        rows = composite_rows(po, "FULL_VALIDATION_658", ("Model",))
        row = [r for r in rows if r["track"] == "A"][0]
        # All per-GPU P99 ratios are 1.0 -> P99-only index must be 100.
        self.assertAlmostEqual(row["pin99_only_index"], 100.0, places=10)
        # Upper tail dimension excludes the P99-only interpretation and is
        # mean of per-GPU (r90+r95+r99)/3.
        expected_upper = np.mean([
            (0.2 + 0.8 + 1.0) / 3, (1 + 1 + 1) / 3, (1.5 + 1.5 + 1) / 3,
            (0.5 + 0.5 + 1) / 3, (1.2 + 0.8 + 1) / 3, (0.9 + 1.1 + 1) / 3,
        ])
        self.assertAlmostEqual(row["upper_pinball_ratio"], expected_upper, places=12)
        self.assertNotAlmostEqual(row["pin99_only_index"], 100.0 / expected_upper)

    def test_upper_dimension_unchanged_when_p90_p95_change_only(self):
        base = [(1, 1, 1, 1.0, 1.0, 1.0)] * 6
        altered = [(1, 1, 1, 2.0, 2.0, 1.0)] * 6
        rb = composite_rows(_synthetic_per_origin(base), "FULL_VALIDATION_658", ("Model",))[0]
        ra = composite_rows(_synthetic_per_origin(altered), "FULL_VALIDATION_658", ("Model",))[0]
        self.assertAlmostEqual(rb["pin99_only_index"], ra["pin99_only_index"], places=12)
        self.assertNotAlmostEqual(rb["upper_pinball_ratio"], ra["upper_pinball_ratio"])

    def test_per_gpu_composite_index_reports_p99_ratio(self):
        m = {"crps": 1.0, "mae": 1.0, "rmse": 1.0, "is80": 1.0,
             "pinball90": 0.4, "pinball95": 0.9, "pinball99": 0.5}
        p = {"crps": 1.0, "mae": 1.0, "rmse": 1.0, "is80": 1.0,
             "pinball90": 0.4, "pinball95": 0.9, "pinball99": 1.0}
        c = composite_index(m, p)
        self.assertAlmostEqual(c["pin99_only_ratio"], 0.5)
        self.assertAlmostEqual(c["pin99_only_index"], 200.0)
        self.assertAlmostEqual(c["dims"]["upper_pinball_p90_p95_p99"], (1 + 1 + 0.5) / 3)


class BootstrapAggregationRegressionTest(unittest.TestCase):
    def test_bootstrap_composite_uses_main_aggregation_order(self):
        po = _synthetic_per_origin()
        reps = 25
        out = bootstrap_entry(po, "FULL_VALIDATION_658", "Model", "A", reps=reps)
        n = PARTITION_INFO["FULL_VALIDATION_658"]["n"]
        idxs = block_indices(n, 24, reps, BOOTSTRAP_SEED)
        from gpu_forecasting.evaluation import GPUS, HORIZONS
        dims_gpu = []
        old_style = []
        for gpu in GPUS:
            pm = po[("FULL_VALIDATION_658", gpu, "Persistence", "A")]
            mm = po[("FULL_VALIDATION_658", gpu, "Model", "A")]
            bc_m = np.mean(mm["crps"][idxs], axis=1)
            bc_p = np.mean(pm["crps"][idxs], axis=1)
            mae = np.sum(mm["mae_sum"][idxs], axis=1) / (n * HORIZONS)
            mae_p = np.sum(pm["mae_sum"][idxs], axis=1) / (n * HORIZONS)
            rmse = np.sqrt(np.sum(mm["sse_sum"][idxs], axis=1) / (n * HORIZONS))
            rmse_p = np.sqrt(np.sum(pm["sse_sum"][idxs], axis=1) / (n * HORIZONS))
            is80 = np.sum(mm["is80_sum"][idxs], axis=1) / (n * HORIZONS)
            is80_p = np.sum(pm["is80_sum"][idxs], axis=1) / (n * HORIZONS)
            point = 0.5 * (mae / mae_p + rmse / rmse_p)
            upper = np.mean([
                np.sum(mm[k][idxs], axis=1) / np.sum(pm[k][idxs], axis=1)
                for k in ("pin90_sum", "pin95_sum", "pin99_sum")], axis=0)
            dims = np.stack([bc_m / bc_p, point, is80 / is80_p, upper], axis=0)
            dims_gpu.append(dims)
            old_style.append(100.0 / np.mean(dims, axis=0))
        dims6 = np.mean(np.asarray(dims_gpu), axis=0)
        expected_reps = 100.0 / np.mean(dims6, axis=0)
        self.assertAlmostEqual(out["composite_index_estimate"],
                               float(np.mean(expected_reps)), places=10)
        # Direct sample field must equal main evaluation composite_rows value.
        row = [r for r in composite_rows(po, "FULL_VALIDATION_658", ("Model",))
               if r["track"] == "A"][0]
        self.assertAlmostEqual(out["composite_index_direct_sample"],
                               row["index_100_over_D"], places=10)
        # The two orders are not equivalent on this heterogeneous synthetic set.
        old_mean = float(np.mean(np.mean(np.asarray(old_style), axis=0)))
        self.assertGreater(abs(out["composite_index_estimate"] - old_mean), 1e-6)

    def test_bootstrap_direct_and_replicate_j_fields(self):
        po = _synthetic_per_origin()
        out = bootstrap_entry(po, "FULL_VALIDATION_658", "Model", "A", reps=10)
        self.assertIn("J_direct_sample", out)
        self.assertIn("J_mean_replicate", out)
        self.assertIn("CRPSS_direct_sample", out)
        self.assertAlmostEqual(out["CRPSS_direct_sample"], 1.0 - out["J_direct_sample"])
        self.assertAlmostEqual(out["CRPSS_mean_replicate"], 1.0 - out["J_mean_replicate"])
        # Constant ratios make direct and replicate J equal exactly.
        self.assertAlmostEqual(out["J_direct_sample"], out["J_mean_replicate"], places=12)


class PITRegressionTest(unittest.TestCase):
    def test_exact_atom_coincidence_left_right_and_jump(self):
        pmf = np.array([0.2, 0.3, 0.5])
        atoms = np.array([0.0, 1.0, 2.0])
        lo, hi, jump = pit_interval(pmf, atoms, 1.0)
        self.assertAlmostEqual(lo, 0.2)
        self.assertAlmostEqual(hi, 0.5)
        self.assertAlmostEqual(jump, 0.3)

    def test_float_roundoff_coincidence_is_recognized(self):
        # Real frozen-data example: both values are the same 2-decimal demand
        # 2991.18 but differ by ~9e-13 (2 ULP) from two float64 paths.
        atom = 2991.1799999998907
        y = 2991.17999999989
        self.assertNotEqual(atom, y)
        pmf = np.array([0.1, 0.25, 0.65])
        atoms = np.array([atom - 1.0, atom, atom + 1.0])
        lo, hi, jump = pit_interval(pmf, atoms, y)
        self.assertAlmostEqual(lo, 0.1)
        self.assertAlmostEqual(hi, 0.35)
        self.assertAlmostEqual(jump, 0.25)
        # Disabling the ULP guard demonstrates the raw strict-inequality miss.
        _, _, jump0 = pit_interval(pmf, atoms, y, coincidence_ulps=0)
        self.assertEqual(jump0, 0.0)

    def test_true_non_atom_position_has_zero_jump(self):
        pmf = np.array([0.2, 0.3, 0.5])
        atoms = np.array([0.0, 1.0, 2.0])
        for y in (0.5, 1.000001, 1.0001, 1.5):
            lo, hi, jump = pit_interval(pmf, atoms, y)
            self.assertEqual(jump, 0.0)
            self.assertAlmostEqual(lo, hi)
        lo, hi, jump = pit_interval(pmf, atoms, 1.5)
        self.assertAlmostEqual(lo, 0.5)
        self.assertAlmostEqual(hi, 0.5)

    def test_pit_outside_support_boundaries(self):
        pmf = np.array([0.2, 0.3, 0.5])
        atoms = np.array([0.0, 1.0, 2.0])
        self.assertEqual(pit_interval(pmf, atoms, -1.0), (0.0, 0.0, 0.0))
        lo, hi, jump = pit_interval(pmf, atoms, 3.0)
        self.assertAlmostEqual(lo, 1.0)
        self.assertAlmostEqual(hi, 1.0)
        self.assertEqual(jump, 0.0)

    def test_duplicate_atoms_merge_before_pit(self):
        pmf = np.array([0.1, 0.15, 0.25, 0.5])
        atoms = np.array([0.0, 0.0, 1.0, 2.0])
        lo, hi, jump = pit_interval(pmf, atoms, 0.0)
        self.assertAlmostEqual(lo, 0.0)
        self.assertAlmostEqual(hi, 0.25)
        self.assertAlmostEqual(jump, 0.25)

    def test_repaired_qac_map_is_monotone_and_mass_conserving(self):
        rng = np.random.default_rng(4)
        f_less = rng.uniform(0.05, 0.9, 1200)
        jump = rng.uniform(0.0, 0.08, 1200)
        fit = fit_raw_map(f_less, jump, QAC_NODES, minimum_fit_pits=1000)
        values = np.asarray(fit["values"])
        self.assertEqual(values[0], 0.0)
        self.assertEqual(values[-1], 1.0)
        self.assertTrue(np.all(np.diff(values) >= 0.0))
        atoms = np.arange(10, dtype=float)
        pmf = np.full(10, 0.1)
        a, q, diag = calibrate_pmf(pmf, atoms, values=values)
        self.assertTrue(np.array_equal(a, atoms))
        self.assertAlmostEqual(float(q.sum()), 1.0, places=12)
        self.assertTrue(np.all(q >= 0.0))
        self.assertEqual(diag["n_new_atoms"], 0)


class AnchorSemanticsRegressionTest(unittest.TestCase):
    def test_validation_anchor_equals_original_target_curve_and_test(self):
        rng = np.random.default_rng(20261221)
        n = max(data.VALIDATION_ORIGINS) + data.HORIZONS + 1
        y = rng.random((n, data.G)) * 100.0 + 10.0
        sg = rng.random((n, data.G)) * 10.0
        sc = rng.random((n, data.G)) * 5.0
        active = rng.random((n, data.G))
        cal = rng.random((n, 5))
        prep = data.fit_frozen_condition_preprocessor(
            "A10-P01", target_curve=y, submitted_gcu=sg,
            submitted_count=sc, active_gcu=active, calendar=cal,
        )
        codec = construct_ddah(rng.normal(0.0, 100.0, size=(200, 4)))
        vb = data.build_frozen_origin_bundle(
            "A10-P01", "validation", target_curve=y, submitted_gcu=sg,
            submitted_count=sc, active_gcu=active, calendar=cal,
            codec=codec, preprocessor=prep, verify_train_bits=False,
        )
        g = data.GPU_ORDER.index("A10-P01")
        np.testing.assert_array_equal(vb.anchors, y[vb.origins, g])
        self.assertEqual(vb.identity["anchor_rule"], "ORIGINAL_TARGET_DEMAND")
        # The buggy float32 condition inverse path must not be used for
        # validation anchors and must differ from raw Y on this continuous set.
        w = data.frozen_window("A10-P01")
        pos = 6 * w - 6 + g
        z = (vb.conditions[:, 12 * w + pos].astype(np.float64)
             * prep.target_stds[pos] + prep.target_means[pos])
        buggy = np.maximum(0.0, np.expm1(z))
        self.assertGreater(int(np.sum(buggy != vb.anchors)), 0)


if __name__ == "__main__":
    unittest.main()
