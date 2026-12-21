"""Frozen per-origin re-aggregation tests (run when assets are present).

Verify that final baseline tables and corrected composite/P99-only results
recompute field by field from the frozen per-origin scores.
"""
from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from gpu_forecasting.evaluation import load_per_origin, six_gpu_metrics, verify_frozen_tables

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "results" / "frozen" / "EXP-05"
NPZ = FROZEN / "A3_PER_ORIGIN_METRICS.npz"


@unittest.skipUnless(NPZ.is_file(), "frozen per-origin assets not yet assembled")
class FrozenEvaluationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.per_origin = load_per_origin(NPZ)

    def test_frozen_tables_recompute_pass(self):
        """Corrected frozen tables match recomputation in every field."""
        with tempfile.TemporaryDirectory() as td:
            result = verify_frozen_tables(FROZEN, td)
        self.assertTrue(result["all_pass"])
        expected_rows = {
            "TABLE-01_FINAL_BASELINE_VALIDATION_658": 10,
            "TABLE-02_FINAL_BASELINE_HISTORICAL_TEST_660": 10,
            "TABLE-03_FINAL_QAC_ASSESSMENT_327": 5,
            "TABLE-04_FINAL_QAC_HISTORICAL_TEST_660": 5,
            "TABLE-08_FINAL_COMPOSITE_PERFORMANCE_INDEX": 44,
            "TABLE-10_EXACT_DIAGNOSTIC_COMPARISON": 32,
        }
        for check in result["checks"]:
            self.assertEqual(check["status"], "PASS",
                             msg=f"{check['table']}: {check.get('mismatches', [])[:3]}")
            if check["table"] in expected_rows:
                self.assertEqual(check["n_rows_recomputed"], expected_rows[check["table"]])
                self.assertLess(check["max_abs_diff"], 1e-9)

    def test_corrected_p99_only_six_gpu_definition(self):
        from gpu_forecasting.evaluation import composite_rows
        rows = composite_rows(
            self.per_origin, "FULL_VALIDATION_658",
            ("Persistence", "ETS", "B_GIBBS_TRAINED_GIBBS"),
        )
        by = {(r["model"], r["track"]): r for r in rows}
        gibbs_a = by[("B_GIBBS_TRAINED_GIBBS", "A")]
        self.assertAlmostEqual(gibbs_a["pin99_only_index"], 83.4639923865, places=7)
        self.assertAlmostEqual(gibbs_a["upper_pinball_ratio"], 1.0603725143510747, places=12)
        self.assertAlmostEqual(gibbs_a["index_100_over_D"], 106.77073438181235, places=10)
        ets_a = by[("ETS", "A")]
        self.assertAlmostEqual(ets_a["pin99_only_index"], 82.38646543539012, places=7)

    def test_persistence_validation_values(self):
        m = six_gpu_metrics(self.per_origin, "FULL_VALIDATION_658", "Persistence", "A")
        self.assertAlmostEqual(m["crps"], 53.998374678143456, places=12)
        self.assertAlmostEqual(m["j"], 1.0, places=12)
        self.assertAlmostEqual(m["mae"], 64.61602452487791, places=10)
        self.assertAlmostEqual(m["is80"], 456.8344196280186, places=10)

    def test_ncrps_is_mean_of_per_gpu_ratios(self):
        m = six_gpu_metrics(self.per_origin, "FULL_VALIDATION_658", "F_SA_TRAINED_SA256", "B")
        self.assertAlmostEqual(m["ncrps"], 0.047325854937370994, places=12)


if __name__ == "__main__":
    unittest.main()
