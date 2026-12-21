"""Per-call ledger and hard budget gate tests.

Covers: pre-call registration, category/primary/hard budgets, no refund on failure or unknown, state identity verification, read-only history verification, and global budget not exceeded under multi-process concurrency. Tests do not call any SA SDK.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

from gpu_forecasting.sa_ledger import (
    BudgetExceeded,
    LedgerError,
    SALedger,
    sha256_file,
)

SMALL_CAPS = {
    "prediction": 4,
    "training": 2,
    "research_comparison": 2,
    "diagnostic_recovery": 2,
}


def make_ledger(tmp: str, **kwargs) -> SALedger:
    params = dict(category_caps=dict(SMALL_CAPS), primary_cap=5, hard_cap=10)
    params.update(kwargs)
    return SALedger(Path(tmp), **params)


class LedgerCoreTest(unittest.TestCase):
    def test_reserve_finish_and_summary(self):
        with tempfile.TemporaryDirectory() as td:
            ledger = make_ledger(td)
            ledger.begin_run(run_id="RUN-A", category="prediction", planned_calls=2,
                             metadata={"purpose": "unit-test"})
            a1 = ledger.reserve(category="prediction", run_id="RUN-A", context={"call": 0})
            ledger.finish(a1, ok=True, samples=32, wall_seconds=0.01)
            a2 = ledger.reserve(category="prediction", run_id="RUN-A", context={"call": 1})
            ledger.finish(a2, ok=False, samples=0, error="synthetic failure")
            summary = ledger.summary()
            self.assertEqual(summary["total_attempts"], 2)
            self.assertEqual(summary["categories"]["prediction"]["attempts"], 2)
            self.assertEqual(summary["categories"]["prediction"]["ok"], 1)
            self.assertEqual(summary["categories"]["prediction"]["failed"], 1)
            self.assertEqual(summary["runs"]["RUN-A"]["attempts"], 2)
            self.assertEqual(summary["runs"]["RUN-A"]["failed"], 1)
            self.assertTrue(ledger.verify()["all_pass"])
            rows = ledger.read_rows()
            self.assertEqual([r["event"] for r in rows], ["RUN", "INTENT", "RESULT", "INTENT", "RESULT"])

    def test_category_and_run_plan_caps(self):
        with tempfile.TemporaryDirectory() as td:
            ledger = make_ledger(td)
            with self.assertRaises(BudgetExceeded):
                ledger.begin_run(run_id="TOO-BIG", category="prediction", planned_calls=5)
            ledger.begin_run(run_id="RUN-B", category="prediction", planned_calls=1)
            ledger.reserve(category="prediction", run_id="RUN-B")
            with self.assertRaises(BudgetExceeded):
                ledger.reserve(category="prediction", run_id="RUN-B")

    def test_primary_and_hard_caps(self):
        with tempfile.TemporaryDirectory() as td:
            ledger = make_ledger(td)
            ledger.begin_run(run_id="P", category="prediction", planned_calls=3)
            ledger.begin_run(run_id="T", category="training", planned_calls=2)
            for _ in range(3):
                ledger.reserve(category="prediction", run_id="P")
            for _ in range(2):
                ledger.reserve(category="training", run_id="T")
            with self.assertRaises(BudgetExceeded):
                ledger.reserve(category="prediction", run_id="P")
            # primary cap 5 = 3 prediction + 2 training
            self.assertEqual(ledger.summary()["primary_attempts"], 5)

            with tempfile.TemporaryDirectory() as td2:
                l2 = SALedger(Path(td2), category_caps={
                    "prediction": 1, "training": 1,
                    "research_comparison": 5, "diagnostic_recovery": 5,
                }, primary_cap=10, hard_cap=12)
                l2.begin_run(run_id="D", category="diagnostic_recovery", planned_calls=5)
                for _ in range(5):
                    l2.reserve(category="diagnostic_recovery", run_id="D")
                l2.begin_run(run_id="R", category="research_comparison", planned_calls=5)
                for _ in range(5):
                    l2.reserve(category="research_comparison", run_id="R")
                l2.begin_run(run_id="P2", category="prediction", planned_calls=1)
                l2.reserve(category="prediction", run_id="P2")
                l2.begin_run(run_id="T2", category="training", planned_calls=1)
                l2.reserve(category="training", run_id="T2")
                self.assertEqual(l2.summary()["total_attempts"], 12)
                self.assertEqual(l2.summary()["headroom"], 0)
                with self.assertRaises(BudgetExceeded):
                    l2.reserve(category="research_comparison", run_id="R")

    def test_unknown_close_does_not_refund(self):
        with tempfile.TemporaryDirectory() as td:
            ledger = make_ledger(td)
            ledger.begin_run(run_id="RUN-U", category="diagnostic_recovery", planned_calls=2)
            ledger.reserve(category="diagnostic_recovery", run_id="RUN-U", context={"n": 0})
            closed = ledger.close_unknown(note="interrupted")
            self.assertEqual(len(closed), 1)
            self.assertEqual(closed[0]["status"], "UNKNOWN_CONSERVATIVE")
            summary = ledger.summary()
            self.assertEqual(summary["categories"]["diagnostic_recovery"]["attempts"], 1)
            self.assertEqual(
                summary["categories"]["diagnostic_recovery"]["unknown_conservative"], 1)
            self.assertEqual(summary["rows"]["unknown_conservative"], 1)

    def test_state_caps_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            ledger = make_ledger(td)
            ledger.begin_run(run_id="X", category="prediction", planned_calls=1)
            ledger.reserve(category="prediction", run_id="X")
            with self.assertRaises(LedgerError):
                SALedger(Path(td), category_caps={
                    "prediction": 5, "training": 1,
                    "research_comparison": 1, "diagnostic_recovery": 1,
                }, primary_cap=5, hard_cap=10)

    def test_history_check_read_only(self):
        with tempfile.TemporaryDirectory() as td:
            history = Path(td) / "history.jsonl"
            history.write_text('{"event":"RUN"}\n{"event":"RUN"}\n', encoding="utf-8")
            digest = sha256_file(history)
            ledger = make_ledger(
                td,
                history_ledger_path=history,
                history_ledger_attempts=2,
                history_ledger_sha256=digest,
            )
            self.assertTrue(ledger.history_check()["all_pass"])
            self.assertEqual(sha256_file(history), digest)
            bad = make_ledger(
                td,
                history_ledger_path=history,
                history_ledger_attempts=3,
                history_ledger_sha256=digest,
            )
            self.assertFalse(bad.history_check()["all_pass"])
            self.assertEqual(sha256_file(history), digest)

    def test_multi_process_global_cap_not_exceeded(self):
        script = textwrap.dedent(
            """
            import sys
            from pathlib import Path
            from gpu_forecasting.sa_ledger import SALedger, BudgetExceeded

            d, run_id = sys.argv[1], sys.argv[2]
            ledger = SALedger(
                Path(d),
                category_caps={"prediction": 6, "training": 1,
                               "research_comparison": 1, "diagnostic_recovery": 1},
                primary_cap=7,
                hard_cap=9,
            )
            try:
                ledger.begin_run(run_id=run_id, category="prediction", planned_calls=6)
            except BudgetExceeded:
                print(0)
                raise SystemExit(0)
            done = 0
            while True:
                try:
                    attempt = ledger.reserve(category="prediction", run_id=run_id)
                except BudgetExceeded:
                    break
                ledger.finish(attempt, ok=True, samples=1)
                done += 1
            print(done)
            """
        )
        with tempfile.TemporaryDirectory() as td:
            script_path = Path(td) / "worker.py"
            script_path.write_text(script, encoding="utf-8")
            procs = [
                subprocess.Popen(
                    [sys.executable, str(script_path), td, f"WORKER-{i}"],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                for i in range(4)
            ]
            outputs = []
            for proc in procs:
                out, err = proc.communicate(timeout=60)
                self.assertEqual(proc.returncode, 0, err)
                outputs.append(int(out.strip().splitlines()[-1]))
            self.assertEqual(sum(outputs), 6, outputs)
            ledger = SALedger(
                Path(td),
                category_caps={"prediction": 6, "training": 1,
                               "research_comparison": 1, "diagnostic_recovery": 1},
                primary_cap=7,
                hard_cap=9,
            )
            summary = ledger.summary()
            self.assertEqual(summary["total_attempts"], 6)
            self.assertEqual(summary["categories"]["prediction"]["attempts"], 6)
            self.assertTrue(ledger.verify()["all_pass"])
            rows = ledger.read_rows()
            intents = [r for r in rows if r.get("event") == "INTENT"]
            self.assertEqual(len(intents), 6)
            self.assertEqual(len({r["attempt_id"] for r in intents}), 6)


if __name__ == "__main__":
    unittest.main()
