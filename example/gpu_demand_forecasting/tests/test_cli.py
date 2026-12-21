"""CLI tests for default non-execution of expensive computation and explicit gating."""
from __future__ import annotations

import contextlib
import io
import unittest

from gpu_forecasting.cli import main


class CLITest(unittest.TestCase):
    def _run(self, argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            try:
                code = main(argv)
            except SystemExit as exc:
                code = int(exc.code)
        return code, out.getvalue()

    def test_status_runs_offline(self):
        code, text = self._run(["status"])
        self.assertEqual(code, 0)
        self.assertIn("expensive_compute_default", text)
        self.assertIn("real_sdk_call_authorized", text)

    def test_train_without_execute_prints_plan(self):
        code, text = self._run(["train", "--backend", "gibbs"])
        self.assertEqual(code, 0)
        self.assertIn("[PLAN]", text)

    def test_sa_train_blocked_without_sdk_flag(self):
        code, text = self._run(["train", "--backend", "sa"])
        self.assertEqual(code, 2)
        self.assertIn("[BLOCKED]", text)

    def test_sa_predict_blocked_without_sdk_flag(self):
        code, text = self._run(["predict", "--backend", "sa"])
        self.assertEqual(code, 2)

    def test_full_reproduction_requires_cost_flag(self):
        code, text = self._run(["reproduce", "--level", "full", "--execute"])
        self.assertEqual(code, 3)
        self.assertIn("i-understand-cost", text)

    def test_aggregate_reproduction_is_offline(self):
        import os
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "results"
            (root / "frozen" / "EXP-05").mkdir(parents=True)
            old = os.environ.get("GPU_FORECASTING_RESULTS")
            os.environ["GPU_FORECASTING_RESULTS"] = str(root)
            try:
                code, text = self._run(["reproduce", "--level", "aggregate"])
            finally:
                if old is None:
                    os.environ.pop("GPU_FORECASTING_RESULTS", None)
                else:
                    os.environ["GPU_FORECASTING_RESULTS"] = old
            # Missing frozen assets must be reported explicitly without crashing;
            # output must stay inside the isolated results/generated tree.
            self.assertEqual(code, 1)
            self.assertTrue((root / "generated" / "reproduce" / "REPRODUCTION_AGGREGATE.json").is_file())

    def test_calibrate_without_execute_prints_plan(self):
        code, text = self._run(["calibrate", "--input", "missing.json"])
        self.assertEqual(code, 0)
        self.assertIn("[PLAN]", text)


if __name__ == "__main__":
    unittest.main()
