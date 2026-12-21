"""SA ledger interruption consistency regressions.

Covers failures of reserve/finish in INTENT, state, registry, and RESULT write windows; partial JSONL, duplicate/orphan/illegal RESULT, seq gaps, legacy torn state, budget exhaustion, conservative closure of cross-process unfinished INTENTs, and HOLD for unexplainable state.

All tests use temporary mock ledgers and do not call any SA SDK.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from gpu_forecasting.sa_ledger import (
    BudgetExceeded,
    LedgerError,
    SALedger,
)

SMALL_CAPS = {
    "prediction": 4,
    "training": 2,
    "research_comparison": 2,
    "diagnostic_recovery": 2,
}
SRC_ROOT = Path(__file__).resolve().parents[1] / "src"


def make_ledger(td, **kwargs) -> SALedger:
    params = dict(category_caps=dict(SMALL_CAPS), primary_cap=5, hard_cap=10)
    params.update(kwargs)
    return SALedger(Path(td), **params)


def _rows(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


class ReserveWindowTest(unittest.TestCase):
    def test_append_failure_before_intent_is_clean(self):
        with tempfile.TemporaryDirectory() as td:
            ledger = make_ledger(td)
            ledger.begin_run(run_id="R", category="prediction", planned_calls=2)
            with patch.object(ledger, "_append", side_effect=OSError("boom")):
                with self.assertRaises(OSError):
                    ledger.reserve(category="prediction", run_id="R")
            reopened = make_ledger(td)
            verification = reopened.verify()
            self.assertTrue(verification["all_pass"], verification["problems"])
            self.assertEqual(verification["summary"]["total_attempts"], 0)
            opened = reopened.reserve(category="prediction", run_id="R")
            reopened.finish(opened, ok=True, samples=1)
            self.assertTrue(reopened.verify()["all_pass"])

    def test_state_failure_after_intent_requires_conservative_recovery(self):
        with tempfile.TemporaryDirectory() as td:
            ledger = make_ledger(td)
            ledger.begin_run(run_id="R", category="prediction", planned_calls=2)
            with patch.object(ledger, "_write_state", side_effect=OSError("boom")):
                with self.assertRaises(OSError):
                    ledger.reserve(category="prediction", run_id="R")
            reopened = make_ledger(td)
            verification = reopened.verify()
            self.assertFalse(verification["all_pass"])
            self.assertTrue(any("lags behind" in p for p in verification["problems"]))
            # A new instance and the unfinished INTENT belong to the same PID but different sessions: cannot prove there is no active executor.
            with self.assertRaises(LedgerError):
                reopened.recover_pending(note="test")
            report = reopened.recover_pending(force_unknown=True, note="test")
            self.assertEqual(len(report["closed_unknown"]), 1)
            self.assertTrue(report["verification"]["all_pass"])
            self.assertEqual(report["verification"]["summary"]["total_attempts"], 1)
            self.assertEqual(
                report["verification"]["summary"]["categories"]["prediction"]["attempts"],
                1,
            )
            # No budget refund: the same run has only 1 planned call remaining.
            again = reopened.reserve(category="prediction", run_id="R")
            reopened.finish(again, ok=True, samples=1)
            with self.assertRaises(BudgetExceeded):
                reopened.reserve(category="prediction", run_id="R")

    def test_result_append_failure_is_closed_as_unknown(self):
        with tempfile.TemporaryDirectory() as td:
            ledger = make_ledger(td)
            ledger.begin_run(run_id="R", category="prediction", planned_calls=2)
            attempt = ledger.reserve(category="prediction", run_id="R")
            with patch.object(ledger, "_append", side_effect=OSError("boom")):
                with self.assertRaises(OSError):
                    ledger.finish(attempt, ok=True, samples=2)
            reopened = make_ledger(td)
            report = reopened.recover_pending(force_unknown=True, note="test")
            self.assertTrue(report["verification"]["all_pass"])
            result_rows = [
                r for r in _rows(reopened.ledger_path) if r.get("event") == "RESULT"
            ]
            self.assertEqual(result_rows[-1]["status"], "UNKNOWN_CONSERVATIVE")
            self.assertEqual(
                report["verification"]["summary"]["total_attempts"], 1
            )

    def test_registry_failure_repairs_only_forward(self):
        with tempfile.TemporaryDirectory() as td:
            registry = Path(td) / "REGISTRY.json"
            ledger = SALedger(
                Path(td) / "ledger",
                category_caps=dict(SMALL_CAPS), primary_cap=5, hard_cap=10,
                contract={"cap": 10, "registry_path": str(registry)},
                budget_config_sha256="a" * 64,
            )
            ledger.begin_run(run_id="R", category="prediction", planned_calls=2)
            with patch.object(ledger, "_write_registry", side_effect=OSError("boom")):
                with self.assertRaises(OSError):
                    ledger.reserve(category="prediction", run_id="R")
            reopened = SALedger(
                Path(td) / "ledger",
                category_caps=dict(SMALL_CAPS), primary_cap=5, hard_cap=10,
                contract={"cap": 10, "registry_path": str(registry)},
                budget_config_sha256="a" * 64,
            )
            before = reopened.verify()
            self.assertFalse(before["all_pass"])
            self.assertTrue(
                any("registry" in p for p in before["problems"]),
                before["problems"],
            )
            report = reopened.recover_pending(force_unknown=True, note="test")
            self.assertTrue(report["registry_repaired"])
            self.assertTrue(report["verification"]["all_pass"])
            registry_data = json.loads(registry.read_text())
            entry = registry_data["contracts"][reopened.contract_id]
            self.assertEqual(entry["total_attempts"], 1)
            self.assertEqual(entry["ledgers"][str(reopened.dir.resolve())], 1)


class CorruptLedgerTest(unittest.TestCase):
    def test_partial_jsonl_tail_hold(self):
        with tempfile.TemporaryDirectory() as td:
            ledger = make_ledger(td)
            ledger.begin_run(run_id="R", category="prediction", planned_calls=1)
            ledger.reserve(category="prediction", run_id="R")
            with open(ledger.ledger_path, "a", encoding="utf-8") as fh:
                fh.write('{"event":"RESULT"')
            reopened = make_ledger(td)
            verification = reopened.verify()
            self.assertFalse(verification["all_pass"])
            self.assertTrue(
                any("not complete JSON" in p for p in verification["problems"])
            )
            with self.assertRaises(LedgerError):
                reopened.recover_pending(force_unknown=True, note="test")

    def test_duplicate_result_hold(self):
        with tempfile.TemporaryDirectory() as td:
            ledger = make_ledger(td)
            ledger.begin_run(run_id="R", category="prediction", planned_calls=2)
            attempt = ledger.reserve(category="prediction", run_id="R")
            result = ledger.finish(attempt, ok=True, samples=1)
            with open(ledger.ledger_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(result) + "\n")
            reopened = make_ledger(td)
            verification = reopened.verify()
            self.assertFalse(verification["all_pass"])
            self.assertTrue(any("Duplicate RESULT" in p for p in verification["problems"]))
            with self.assertRaises(LedgerError):
                reopened.recover_pending(force_unknown=True, note="test")

    def test_orphan_result_hold(self):
        with tempfile.TemporaryDirectory() as td:
            ledger = make_ledger(td)
            ledger.begin_run(run_id="R", category="prediction", planned_calls=2)
            attempt = ledger.reserve(category="prediction", run_id="R")
            result = ledger.finish(attempt, ok=True, samples=1)
            orphan = dict(result)
            orphan["attempt_id"] = "ATT-000002"
            orphan["seq"] = 2
            with open(ledger.ledger_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(orphan) + "\n")
            reopened = make_ledger(td)
            self.assertFalse(reopened.verify()["all_pass"])
            with self.assertRaises(LedgerError):
                reopened.recover_pending(force_unknown=True, note="test")

    def test_illegal_result_status_hold(self):
        with tempfile.TemporaryDirectory() as td:
            ledger = make_ledger(td)
            ledger.begin_run(run_id="R", category="prediction", planned_calls=1)
            attempt = ledger.reserve(category="prediction", run_id="R")
            result = ledger.finish(attempt, ok=True, samples=1)
            illegal = dict(result)
            illegal["status"] = "MAYBE"
            ledger.ledger_path.write_text(
                "\n".join(
                    json.dumps(row) for row in _rows(ledger.ledger_path)
                    if row.get("event") != "RESULT"
                ) + "\n"
            )
            with open(ledger.ledger_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(illegal) + "\n")
            reopened = make_ledger(td)
            verification = reopened.verify()
            self.assertFalse(verification["all_pass"])
            self.assertTrue(any("invalid status" in p for p in verification["problems"]))
            with self.assertRaises(LedgerError):
                reopened.recover_pending(force_unknown=True, note="test")

    def test_seq_gap_hold(self):
        with tempfile.TemporaryDirectory() as td:
            ledger = make_ledger(td)
            ledger.begin_run(run_id="R", category="prediction", planned_calls=1)
            row = {
                "schema": "GPU_FORECASTING_SA_ATTEMPT_V2",
                "contract_id": ledger.contract_id,
                "event": "INTENT", "attempt_id": "ATT-000002", "seq": 2,
                "run_id": "R", "category": "prediction", "context": {},
                "timestamp_utc": "2026-12-13T00:00:00Z",
            }
            with open(ledger.ledger_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
            reopened = make_ledger(td)
            self.assertFalse(reopened.verify()["all_pass"])
            with self.assertRaises(LedgerError):
                reopened.recover_pending(force_unknown=True, note="test")

    def test_state_ahead_of_intents_hold(self):
        with tempfile.TemporaryDirectory() as td:
            ledger = make_ledger(td)
            ledger.begin_run(run_id="R", category="prediction", planned_calls=2)
            state = json.loads(ledger.state_path.read_text())
            state["total_attempts"] = 1
            state["categories"]["prediction"] = 1
            state["runs"]["R"]["attempts"] = 1
            state["last_intent_seq"] = 1
            ledger.state_path.write_text(json.dumps(state))
            reopened = make_ledger(td)
            self.assertFalse(reopened.verify()["all_pass"])
            with self.assertRaises(LedgerError):
                reopened.recover_pending(force_unknown=True, note="test")
            with self.assertRaises(LedgerError):
                reopened.reserve(category="prediction", run_id="R")

    def test_legacy_r3_complete_rows_still_readable(self):
        with tempfile.TemporaryDirectory() as td:
            ledger = make_ledger(td)
            ledger.begin_run(run_id="R", category="prediction", planned_calls=1)
            attempt = ledger.reserve(category="prediction", run_id="R")
            ledger.finish(attempt, ok=True, samples=1)
            state = json.loads(ledger.state_path.read_text())
            state.pop("last_intent_seq", None)
            ledger.state_path.write_text(json.dumps(state))
            rows = _rows(ledger.ledger_path)
            for row in rows:
                row.pop("owner", None)
            ledger.ledger_path.write_text(
                "\n".join(json.dumps(row) for row in rows) + "\n"
            )
            reopened = make_ledger(td)
            verification = reopened.verify()
            self.assertTrue(verification["all_pass"], verification["problems"])
            self.assertEqual(
                verification["summary"]["last_intent_seq"],
                verification["summary"]["total_attempts"],
            )


class RunAndIdentityTest(unittest.TestCase):
    def test_begin_run_crash_rebuilds_from_run_row(self):
        with tempfile.TemporaryDirectory() as td:
            ledger = make_ledger(td)
            with patch.object(ledger, "_write_state", side_effect=OSError("boom")):
                with self.assertRaises(OSError):
                    ledger.begin_run(run_id="R", category="prediction",
                                     planned_calls=2)
            reopened = make_ledger(td)
            report = reopened.recover_pending(note="test")
            self.assertTrue(report["verification"]["all_pass"])
            self.assertIn("R", report["verification"]["summary"]["runs"])
            self.assertEqual(
                report["verification"]["summary"]["runs"]["R"]["attempts"], 0
            )
            reopened.reserve(category="prediction", run_id="R")

    def test_cross_instance_finish_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            first = make_ledger(td)
            first.begin_run(run_id="R", category="prediction", planned_calls=1)
            attempt = first.reserve(category="prediction", run_id="R")
            second = make_ledger(td)
            with self.assertRaises(LedgerError):
                second.finish(attempt, ok=True, samples=1)

    def test_dead_owner_unknown_closed_without_force(self):
        with tempfile.TemporaryDirectory() as td:
            script = f"""
import os, sys
sys.path.insert(0, {str(SRC_ROOT)!r})
from pathlib import Path
from gpu_forecasting.sa_ledger import SALedger
caps = {SMALL_CAPS!r}
ledger = SALedger(Path({td!r}), category_caps=dict(caps), primary_cap=5, hard_cap=10)
ledger.begin_run(run_id='R', category='prediction', planned_calls=2)
ledger.reserve(category='prediction', run_id='R')
os._exit(0)
"""
            subprocess.run(
                [sys.executable, "-c", script], check=True,
                env={**os.environ, "PYTHONPATH": str(SRC_ROOT)},
            )
            reopened = make_ledger(td)
            self.assertFalse(reopened.verify()["all_pass"])
            verification = reopened.assert_usable(note="test")
            self.assertTrue(verification["all_pass"])
            self.assertEqual(verification["summary"]["total_attempts"], 1)
            self.assertEqual(
                verification["summary"]["rows"]["unknown_conservative"], 1
            )


if __name__ == "__main__":
    unittest.main()
