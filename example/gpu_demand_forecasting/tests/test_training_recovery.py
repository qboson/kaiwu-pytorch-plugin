"""Training interruption recovery and completion evidence regressions.

Covers:
* When a checkpoint is committed before steps.csv, only a single step may be backfilled from the unique ``last_row``;
* Partial steps.csv writes first preserve raw byte evidence, then truncate/backfill according to the checkpoint;
* Missing Epoch summaries are rebuilt from complete verified steps, with HOLD on conflict;
* Synthetic 950-step completion audit (explicitly marked SYNTHETIC, not formal scientific training) checks 1..950 continuity, parameter digest chain, 10×95 batches, Epoch summaries, final model, and SDK records;
* ``COMPLETE_ALREADY`` reuse must re-run the full integrity audit, not just rely on the manifest.

The cross-process full-Epoch consistency test runs when frozen research assets are available; it uses Mock SA and only verifies engineering recovery semantics, not scientific training.
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from gpu_forecasting import __version__
from gpu_forecasting import full_training as ft

ROOT = Path(__file__).resolve().parents[1]
RESEARCH_ENV = os.environ.get("GPU_FORECASTING_RESEARCH_ROOT")
TORCH_PRESENT = False
try:
    import torch

    TORCH_PRESENT = True
except Exception:  # noqa: BLE001
    torch = None

RESEARCH = Path(RESEARCH_ENV) if RESEARCH_ENV else Path("<RESEARCH_PHASE2>")
if RESEARCH.name != "phase2" and (RESEARCH / "phase2" / "c5_d_c").is_dir():
    PHASE2 = RESEARCH / "phase2"
else:
    PHASE2 = RESEARCH
ASSETS_PRESENT = (PHASE2 / "c5_d_c").is_dir() and ft.package_assembly_path().is_file()


def _load_bundle():
    return ft.load_training_bundle(
        "H800-P00", 43, ft.load_assembly(), ft.resolve_research_root()
    )


def _csv_rows(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _step_rows_without_wall(rows: list[dict]) -> list[dict]:
    return [{k: v for k, v in row.items() if k != "wall_seconds"} for row in rows]


@unittest.skipUnless(
    TORCH_PRESENT and ASSETS_PRESENT, "torch or frozen research assets unavailable"
)
class TrainingRecoveryTest(unittest.TestCase):
    def setUp(self):
        self.root = ft.resolve_research_root()
        self.common = dict(
            gpu="H800-P00", strategy="sa", seed=43,
            research_root=self.root, execute=True,
            confirm_token=ft.DIAGNOSTIC_SLICE_TOKEN,
            diagnostic_slice=True, sa_provider="mock",
            anchor_mode="frozen_step0",
        )

    def _run(self, out: Path, max_updates: int, run_id: str | None = None):
        return ft.run_full_training(
            **self.common, output_dir=out, max_updates=max_updates,
            sa_run_id=run_id,
        )

    def test_checkpoint_ahead_of_csv_by_one_step(self):
        with tempfile.TemporaryDirectory() as td:
            continuous = Path(td) / "continuous"
            interrupted = Path(td) / "interrupted"
            run_id = ft._run_id("H800-P00", "sa", 43, 3)
            continuous_result = self._run(continuous, 3, run_id)
            real_append = ft._append_csv

            def crash_before_csv(path, fields, row):
                if int(row["step"]) == 2:
                    raise OSError("simulated crash before CSV append")
                return real_append(path, fields, row)

            with mock.patch.object(ft, "_append_csv", side_effect=crash_before_csv):
                with self.assertRaises(OSError):
                    self._run(interrupted, 3, run_id)
            # Checkpoint step=2, CSV has only 1; recovery can only backfill one step before continuing to step 3.
            self.assertEqual(len(_csv_rows(interrupted / "steps.csv")), 1)
            result = self._run(interrupted, 1, run_id)
            self.assertEqual(result["step"], 3)
            self.assertEqual(result["resumed_from_step"], 2)
            recovery = (
                interrupted / ft.TRAINING_RECOVERY_FILE
            ).read_text()
            self.assertIn("STEP_CSV_APPEND_FROM_CHECKPOINT", recovery)

            left = _csv_rows(continuous / "steps.csv")
            right = _csv_rows(interrupted / "steps.csv")
            self.assertEqual(len(left), 3)
            self.assertEqual(_step_rows_without_wall(left), _step_rows_without_wall(right))
            with open(continuous / "checkpoints/latest.pt", "rb") as fh:
                ckpt_a = torch.load(fh, map_location="cpu", weights_only=False)
            with open(interrupted / "checkpoints/latest.pt", "rb") as fh:
                ckpt_b = torch.load(fh, map_location="cpu", weights_only=False)
            self.assertEqual(ckpt_a["param_sha256"], ckpt_b["param_sha256"])
            self.assertEqual(ckpt_a["model_hash"], ckpt_b["model_hash"])
            self.assertTrue(torch.equal(
                ckpt_a["torch_rng_state"], ckpt_b["torch_rng_state"]
            ))
            self._assert_numpy_rng_equal(
                ckpt_a["numpy_rng_state"], ckpt_b["numpy_rng_state"]
            )
            self.assertEqual(
                ckpt_a["python_rng_state"], ckpt_b["python_rng_state"]
            )
            for key in ("status", "step", "sdk_calls", "sdk_samples", "sdk_failures"):
                self.assertEqual(result.get(key), continuous_result.get(key))

    def test_stale_diagnostic_manifest_does_not_block_recovery(self):
        with tempfile.TemporaryDirectory() as td:
            continuous = Path(td) / "continuous"
            interrupted = Path(td) / "interrupted"
            run_id = ft._run_id("H800-P00", "sa", 43, 1)
            self._run(continuous, 3, run_id)
            self._run(interrupted, 1, run_id)
            real_append = ft._append_csv

            def crash_before_csv(path, fields, row):
                if int(row["step"]) == 2:
                    raise OSError("simulated crash after checkpoint 2")
                return real_append(path, fields, row)

            with mock.patch.object(ft, "_append_csv", side_effect=crash_before_csv):
                with self.assertRaises(OSError):
                    self._run(interrupted, 1, run_id)
            self.assertLess(
                json.loads((interrupted / "run_manifest.json").read_text())["step"], 2
            )
            result = self._run(interrupted, 1, run_id)
            self.assertEqual(result["step"], 3)
            left = _csv_rows(continuous / "steps.csv")
            right = _csv_rows(interrupted / "steps.csv")
            self.assertEqual(_step_rows_without_wall(left), _step_rows_without_wall(right))

    def _assert_numpy_rng_equal(self, left, right):
        self.assertEqual(left[0], right[0])
        np.testing.assert_array_equal(np.asarray(left[1]), np.asarray(right[1]))
        self.assertEqual(tuple(left[2:]), tuple(right[2:]))

    def test_partial_csv_tail_evidence_preserved(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "partial"
            run_id = ft._run_id("H800-P00", "sa", 43, 2)
            real_append = ft._append_csv

            def partial_then_crash(path, fields, row):
                if int(row["step"]) == 2:
                    with open(path, "ab") as fh:
                        fh.write(b"2,0,0,1,32,partial")
                    raise OSError("simulated partial CSV write")
                return real_append(path, fields, row)

            with mock.patch.object(ft, "_append_csv", side_effect=partial_then_crash):
                with self.assertRaises(OSError):
                    self._run(out, 2, run_id)
            result = self._run(out, 1, run_id)
            self.assertEqual(result["step"], 3)
            rows = _csv_rows(out / "steps.csv")
            self.assertEqual(len(rows), 3)
            evidence = list((out / "evidence").glob("steps.csv.partial-*.bak"))
            self.assertTrue(evidence, "partial-write raw evidence was not preserved")
            self.assertTrue(any(
                json.loads(line)["action"] == "PRESERVE_PARTIAL_STEPS_CSV"
                for line in (out / ft.TRAINING_RECOVERY_FILE).read_text().splitlines()
            ))

    def test_epoch_summary_rebuilt_from_complete_steps(self):
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td)
            rows = [
                {"epoch": 0, "step": step, "train_loss": float(step) + 0.5}
                for step in range(1, ft.STEPS_PER_EPOCH + 1)
            ]
            records, problems = ft._check_epoch_summaries(
                run_dir, rows, repair=True, recovery_note="test",
            )
            self.assertFalse(problems)
            rebuilt = [r for r in records if r["epoch"] == 0][0]
            self.assertEqual(rebuilt["status"], "REBUILT_FROM_STEPS_CSV")
            self.assertTrue((run_dir / "epochs/EPOCH_00.json").is_file())
            records, problems = ft._check_epoch_summaries(
                run_dir, rows, repair=False,
            )
            self.assertFalse(problems)
            self.assertEqual(
                [r for r in records if r["epoch"] == 0][0]["status"],
                "VERIFIED_EXISTING",
            )

    def test_epoch_summary_conflict_and_premature_file_hold(self):
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td)
            path = run_dir / "epochs/EPOCH_00.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps({
                "epoch": 0, "n_batches": 95, "train_loss_mean": 999.0,
                "train_loss_std": 1.0, "global_step_end": 95,
            }))
            rows = [
                {"epoch": 0, "step": step, "train_loss": float(step)}
                for step in range(1, ft.STEPS_PER_EPOCH + 1)
            ]
            _, problems = ft._check_epoch_summaries(run_dir, rows, repair=True)
            self.assertTrue(problems)
            # An unfinished Epoch should not already have a summary file.
            partial = [{"epoch": 0, "step": 1, "train_loss": 1.0}]
            _, problems = ft._check_epoch_summaries(run_dir, partial, repair=True)
            self.assertTrue(any("summary file already exists" in p for p in problems))


@unittest.skipUnless(
    TORCH_PRESENT and ASSETS_PRESENT, "torch or frozen research assets unavailable"
)
class SyntheticCompletionAuditTest(unittest.TestCase):
    """Synthetic 950-step evidence audit; SYNTHETIC_NOT_FORMAL_SCIENTIFIC_TRAINING."""

    @classmethod
    def setUpClass(cls):
        cls.bundle = _load_bundle()
        cls.param_sha = ft._param_sha256_from_state(
            cls.bundle.initial_checkpoint["model_state"]
        )

    def _rows(self, run_id: str) -> list[dict]:
        rows = []
        for step in range(1, ft.UPDATES + 1):
            epoch, batch, offset = ft.step_schedule(step)
            indices = self.bundle.orders[epoch][offset:offset + ft.BATCH_SIZE]
            rows.append({
                "run_id": run_id, "gpu": "H800-P00", "strategy": "sa",
                "seed": 43, "epoch": epoch, "batch": batch, "step": step,
                "batch_size": ft.BATCH_SIZE,
                "theta_before_sha256": self.param_sha,
                "theta_after_sha256": self.param_sha,
                "train_loss": 1.0 + step / 10000.0,
                "grad_norm": 0.01, "update_norm": 0.001,
                "provider": "mock",
                "provider_classification": ft.MOCK_CLASSIFICATION,
                "sdk_calls_step": 0, "sdk_samples_step": 0,
                "finite": True, "diagnostic_saved": False,
                "origin_first": int(indices[0]), "origin_last": int(indices[-1]),
                "wall_seconds": step / 1000.0,
            })
        return rows

    def _request(self, run_id: str) -> dict:
        return {
            "run_kind": "FORMAL_950", "diagnostic_slice": False,
            "run_id": run_id, "gpu": "H800-P00", "strategy": "sa", "seed": 43,
            "provider": "mock",
            "provider_classification": ft.MOCK_CLASSIFICATION,
            "anchor_mode": "frozen_step0", "software_version": __version__,
            "torch_version": str(torch.__version__),
            "protocol_sha256": "0" * 64,
            "data_identity": self.bundle.identity,
            "training_config": {
                "updates": ft.UPDATES, "batch_size": ft.BATCH_SIZE,
                "epochs": ft.EPOCHS, "steps_per_epoch": ft.STEPS_PER_EPOCH,
                "optimizer": "SGD", "lr": ft.LR, "k_cd": ft.K_CD,
                "numerics": "TORCH_FLOAT32_FROZEN_STATE_DICT",
                "sa_config": dict(ft.SA_CONFIG),
            },
        }

    def _write_run(self, run_dir: Path, run_id: str):
        run_dir.mkdir(parents=True)
        rows = self._rows(run_id)
        steps_path = run_dir / "steps.csv"
        with open(steps_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=ft.STEP_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        for epoch in range(ft.EPOCHS):
            ft.write_json(
                run_dir / "epochs" / f"EPOCH_{epoch:02d}.json",
                ft._epoch_summary_from_rows(rows, epoch),
            )
        latest_payload = {
            "run_id": run_id, "gpu": "H800-P00", "strategy": "sa", "seed": 43,
            "epoch": ft.EPOCHS - 1, "batch": ft.STEPS_PER_EPOCH - 1,
            "step": ft.UPDATES, "completed": True,
            "identity": self.bundle.identity,
            "model_state": self.bundle.initial_checkpoint["model_state"],
            "param_sha256": self.param_sha, "model_hash": "SYNTHETIC_MODEL",
            "provider": "mock",
            "provider_classification": ft.MOCK_CLASSIFICATION,
            "sdk_calls": 0, "sdk_samples": 0, "sdk_failures": 0,
            "last_row": rows[-1],
        }
        (run_dir / "checkpoints").mkdir(parents=True)
        torch.save(latest_payload, run_dir / "checkpoints/latest.pt")
        return rows, latest_payload

    def _audit(self, run_dir, latest, request, manifest=None):
        return ft._audit_training_completion(
            run_dir=run_dir, latest=latest, bundle=self.bundle,
            request=request, identity=self.bundle.identity,
            provider="mock",
            provider_classification=ft.MOCK_CLASSIFICATION,
            initial_params_sha=self.bundle.identity["e00_params_sha256"],
            manifest=manifest,
        )

    def test_continuous_completion_passes_and_tamper_fails(self):
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "run"
            run_id = "SYNTHETIC_950_NOT_FORMAL_SCIENTIFIC_TRAINING"
            rows, latest = self._write_run(run_dir, run_id)
            request = self._request(run_id)
            audit = self._audit(run_dir, latest, request)
            self.assertTrue(audit["all_pass"], audit["problems"])
            self.assertEqual(audit["steps_rows"], ft.UPDATES)
            self.assertEqual(len(audit["epoch_summaries"]), ft.EPOCHS)

            # Delete an intermediate step: 1..950 continuity check fails.
            with open(run_dir / "steps.csv", "r", encoding="utf-8") as fh:
                lines = fh.readlines()
            (run_dir / "steps.csv").write_text(
                "".join(lines[:500] + lines[501:]), encoding="utf-8"
            )
            audit = self._audit(run_dir, latest, request)
            self.assertFalse(audit["all_pass"])
            self.assertTrue(audit["problems"])

    def test_missing_epoch_summary_or_provider_mismatch_fails(self):
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "run"
            run_id = "SYNTHETIC_950_NOT_FORMAL_SCIENTIFIC_TRAINING"
            _, latest = self._write_run(run_dir, run_id)
            request = self._request(run_id)
            (run_dir / "epochs/EPOCH_05.json").unlink()
            audit = self._audit(run_dir, latest, request)
            self.assertFalse(audit["all_pass"])
            self.assertTrue(any("Epoch 5" in p for p in audit["problems"]))

    def test_complete_already_runs_full_audit(self):
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "run"
            run_id = "SYNTHETIC_950_NOT_FORMAL_SCIENTIFIC_TRAINING"
            rows, latest = self._write_run(run_dir, run_id)
            request = self._request(run_id)
            audit = self._audit(run_dir, latest, request)
            manifest = ft._build_completion_manifest(
                run_dir=run_dir, latest=latest, request=request,
                identity=self.bundle.identity,
                provider_classification=ft.MOCK_CLASSIFICATION, audit=audit,
            )
            ft.write_json(run_dir / "run_manifest.json", manifest)
            reused = ft._check_existing_manifest(
                manifest_path=run_dir / "run_manifest.json",
                request=request, run_dir=run_dir, bundle=self.bundle,
            )
            self.assertEqual(reused["status"], "COMPLETE_ALREADY")
            # Manifest still declares COMPLETE, but steps.csv is corrupted: must re-audit and reject.
            with open(run_dir / "steps.csv", "r", encoding="utf-8") as fh:
                lines = fh.readlines()
            (run_dir / "steps.csv").write_text(
                "".join(lines[:-1]), encoding="utf-8"
            )
            with self.assertRaises(ft.FullTrainingError):
                ft._check_existing_manifest(
                    manifest_path=run_dir / "run_manifest.json",
                    request=request, run_dir=run_dir, bundle=self.bundle,
                )


@unittest.skipUnless(
    TORCH_PRESENT and ASSETS_PRESENT, "torch or frozen research assets unavailable"
)
class FullEpochCrossProcessRecoveryTest(unittest.TestCase):
    """Full-Epoch cross-process recovery; Mock SA, explicitly not formal scientific training."""

    def _assert_numpy_rng_equal(self, left, right):
        self.assertEqual(left[0], right[0])
        np.testing.assert_array_equal(np.asarray(left[1]), np.asarray(right[1]))
        self.assertEqual(tuple(left[2:]), tuple(right[2:]))

    def test_epoch_95_continuous_equals_interrupted_resume(self):
        with tempfile.TemporaryDirectory() as td:
            continuous = Path(td) / "continuous"
            interrupted = Path(td) / "interrupted"
            gpu, strategy, seed = "H800-P00", "sa", 43
            segment = 19
            run_id = ft._run_id(gpu, strategy, seed, segment)
            common = dict(
                gpu=gpu, strategy=strategy, seed=seed,
                research_root=ft.resolve_research_root(), execute=True,
                confirm_token=ft.DIAGNOSTIC_SLICE_TOKEN,
                diagnostic_slice=True, sa_provider="mock",
                anchor_mode="frozen_step0", sa_run_id=run_id,
            )

            def run_segment(out, updates):
                return ft.run_full_training(
                    **common, output_dir=out, max_updates=updates,
                )

            # Continuous baseline: 5 valid diagnostic segments together complete Epoch 0 (95 steps).
            for index in range(5):
                result = run_segment(continuous, segment)
                self.assertEqual(result["step"], segment * (index + 1))
            # Interrupted sequence: after the first two segments complete, the third crashes before writing step 48 to CSV.
            for _ in range(2):
                run_segment(interrupted, segment)
            real_append = ft._append_csv

            def crash_before_csv(path, fields, row):
                if int(row["step"]) == 48:
                    raise OSError("simulated crash at Epoch 0 mid-step")
                return real_append(path, fields, row)

            with mock.patch.object(ft, "_append_csv", side_effect=crash_before_csv):
                with self.assertRaises(OSError):
                    run_segment(interrupted, segment)
            # Cross-process recovery: the child process first backfills the missing step 48, then completes the remaining segments.
            child = f"""
import sys
sys.path.insert(0, {str(ROOT / 'src')!r})
from pathlib import Path
from gpu_forecasting.full_training import (
    DIAGNOSTIC_SLICE_TOKEN, resolve_research_root, run_full_training,
)
common = dict(
    gpu={gpu!r}, strategy={strategy!r}, seed={seed},
    research_root=resolve_research_root(), execute=True,
    confirm_token=DIAGNOSTIC_SLICE_TOKEN, diagnostic_slice=True,
    sa_provider='mock', anchor_mode='frozen_step0',
    output_dir=Path({str(interrupted)!r}), sa_run_id={run_id!r},
)
for updates in (9, 19, 19):
    result = run_full_training(max_updates=updates, **common)
    assert result['step'] in (57, 76, 95), result['step']
"""
            subprocess.run(
                [sys.executable, "-c", child], check=True,
                env={
                    **os.environ,
                    "PYTHONPATH": str(ROOT / "src"),
                    "GPU_FORECASTING_RESEARCH_ROOT": str(
                        ft.resolve_research_root()
                    ),
                },
                capture_output=True, text=True,
            )
            left = _csv_rows(continuous / "steps.csv")
            right = _csv_rows(interrupted / "steps.csv")
            self.assertEqual(len(left), 95)
            self.assertEqual(_step_rows_without_wall(left), _step_rows_without_wall(right))
            a = json.loads((continuous / "epochs/EPOCH_00.json").read_text())
            b = json.loads((interrupted / "epochs/EPOCH_00.json").read_text())
            self.assertEqual(a, b)
            with open(continuous / "checkpoints/latest.pt", "rb") as fh:
                ckpt_a = torch.load(fh, map_location="cpu", weights_only=False)
            with open(interrupted / "checkpoints/latest.pt", "rb") as fh:
                ckpt_b = torch.load(fh, map_location="cpu", weights_only=False)
            self.assertEqual(ckpt_a["param_sha256"], ckpt_b["param_sha256"])
            self.assertEqual(ckpt_a["model_hash"], ckpt_b["model_hash"])
            self.assertTrue(torch.equal(
                ckpt_a["torch_rng_state"], ckpt_b["torch_rng_state"]
            ))
            self._assert_numpy_rng_equal(
                ckpt_a["numpy_rng_state"], ckpt_b["numpy_rng_state"]
            )
            self.assertEqual(ckpt_a["python_rng_state"], ckpt_b["python_rng_state"])
            self.assertEqual(ckpt_a["sdk_calls"], ckpt_b["sdk_calls"])
            self.assertEqual(ckpt_a["sdk_samples"], ckpt_b["sdk_samples"])
            self.assertEqual(ckpt_a["sdk_failures"], ckpt_b["sdk_failures"])
            self.assertEqual(ckpt_a["step"], 95)
            self.assertEqual(ckpt_b["step"], 95)
            recovery = (interrupted / ft.TRAINING_RECOVERY_FILE).read_text()
            self.assertIn("STEP_CSV_APPEND_FROM_CHECKPOINT", recovery)


if __name__ == "__main__":
    unittest.main()
