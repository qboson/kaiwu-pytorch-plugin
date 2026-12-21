"""Regression tests for the full 950-step training entry point, assembly, and isolation.

When frozen research assets are present and torch is available, Gibbs steps 1/10 and SA step 1 for six GPUs must be ``BYTE_EXACT`` field by field against the S43 diagnostics; otherwise this group of tests skips explicitly. The assembly manifest and 133-item internal asset verification only perform static schema checks when the research root is absent.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from gpu_forecasting.full_training import (
    ASSEMBLY_SCHEMA,
    BATCH_SIZE,
    DIAGNOSTIC_SLICE_TOKEN,
    EPOCHS,
    FULL_RUN_TOKEN,
    GPUS,
    STEPS_PER_EPOCH,
    UPDATES,
    FullTrainingError,
    checkpoint_steps,
    compare_with_frozen_diagnostic,
    load_assembly,
    load_protocol,
    package_assembly_path,
    parse_training_protocol,
    plan_full_training,
    resolve_research_root,
    run_full_training,
    step_schedule,
    verify_assembly,
)

ROOT = Path(__file__).resolve().parents[1]
RESEARCH_ENV = os.environ.get("GPU_FORECASTING_RESEARCH_ROOT", "<RESEARCH_PHASE2>")
RESEARCH = Path(RESEARCH_ENV)
if RESEARCH.name != "phase2" and (RESEARCH / "phase2" / "c5_d_c").is_dir():
    PHASE2 = RESEARCH / "phase2"
else:
    PHASE2 = RESEARCH
ASSETS_PRESENT = (
    (PHASE2 / "c5_d_c").is_dir()
    and (PHASE2 / "c5_d_c/assets/seed43/SEED43_ASSETS.json").is_file()
    and package_assembly_path().is_file()
)
try:
    import torch  # noqa: F401
    TORCH_PRESENT = True
except Exception:  # noqa: BLE001
    TORCH_PRESENT = False


class ProtocolAndSchedulerTest(unittest.TestCase):
    def test_frozen_constants(self):
        self.assertEqual(BATCH_SIZE, 32)
        self.assertEqual(EPOCHS, 10)
        self.assertEqual(STEPS_PER_EPOCH, 95)
        self.assertEqual(UPDATES, 950)
        self.assertIn(0, checkpoint_steps())
        self.assertIn(950, checkpoint_steps())

    def test_scheduler_covers_ten_epochs(self):
        seen = {(e, b) for e in range(EPOCHS) for b in range(STEPS_PER_EPOCH)}
        for step in range(1, UPDATES + 1):
            e, b, offset = step_schedule(step)
            self.assertEqual(offset, b * BATCH_SIZE)
            self.assertIn((e, b), seen)
        self.assertEqual(step_schedule(1), (0, 0, 0))
        self.assertEqual(step_schedule(96), (1, 0, 0))
        self.assertEqual(step_schedule(950), (9, 94, 3008))
        with self.assertRaises(FullTrainingError):
            step_schedule(951)

    def test_parse_training_protocol_lock(self):
        payload = {
            "historical_u0_identity": {
                "batch_size": 32, "epochs": 10, "lr": 0.01,
                "optimizer": "SGD", "k_cd": 5, "Dv": 28, "Dh": 8,
            },
            "training_data": {"A100-P00|S43": {"n_train": 3040}},
            "checkpointing": {"steps": [0, 1, 10, 50, 100, 475, 950]},
            "common_positive_phase": {"same_for_all_strategies": True},
        }
        out = parse_training_protocol(payload, protocol_sha256="x")
        self.assertEqual(out["updates"], 950)
        self.assertEqual(out["steps_per_epoch"], 95)
        self.assertEqual(out["diagnostic_steps"], (1, 10, 50, 100, 475, 950))
        bad = dict(payload)
        bad["historical_u0_identity"] = {
            **payload["historical_u0_identity"], "epochs": 9,
        }
        with self.assertRaises(FullTrainingError):
            parse_training_protocol(bad)

    def test_plan_is_plan_only_and_reports_cost(self):
        for gpu in GPUS:
            plan = plan_full_training(
                gpu=gpu, strategy="gibbs", seed=43,
                output_dir=Path("/tmp/plan_only"),
            )
            self.assertEqual(plan["mode"], "PLAN_ONLY")
            self.assertEqual(plan["full_training"]["updates"], 950)
            self.assertEqual(plan["cost"]["planned_sdk_calls"], 0)
            self.assertEqual(plan["cost"]["actual_sdk_calls_this_release"], 0)
            self.assertFalse(plan["cost"]["formal_training_executed"])
        sa = plan_full_training(
            gpu="A100-P00", strategy="sa", seed=43,
            sa_provider="real_sdk",
            output_dir=Path("/tmp/plan_only"),
        )
        self.assertEqual(sa["cost"]["planned_sdk_calls"], 950 * 32)
        self.assertEqual(
            sa["cost"]["planned_returned_samples"], 950 * 32 * 32
        )
        mock_sa = plan_full_training(
            gpu="A100-P00", strategy="sa", seed=43,
            sa_provider="mock",
            output_dir=Path("/tmp/plan_only"),
        )
        self.assertEqual(mock_sa["cost"]["planned_sdk_calls"], 0)
        self.assertEqual(
            mock_sa["sa"]["provider_classification"],
            "MOCK_VISIBLE_RB_NOT_REAL_SA",
        )

    def test_execute_guards(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(FullTrainingError):
                run_full_training(
                    gpu="A100-P00", strategy="gibbs", seed=43,
                    output_dir=td, execute=True,
                )
            with self.assertRaises(FullTrainingError):
                run_full_training(
                    gpu="A100-P00", strategy="gibbs", seed=43,
                    output_dir=td, execute=True,
                    confirm_token=DIAGNOSTIC_SLICE_TOKEN,
                    max_updates=1,
                )
            with self.assertRaises(FullTrainingError):
                run_full_training(
                    gpu="A100-P00", strategy="sa", seed=43,
                    output_dir=td, execute=True,
                    confirm_token=FULL_RUN_TOKEN,
                    i_understand_full_cost=True,
                    sa_provider="mock",
                )

    def test_cli_plan_only_writes_nothing(self):
        from gpu_forecasting.cli import main

        with tempfile.TemporaryDirectory() as td:
            env = {"GPU_FORECASTING_RESULTS": td}
            out = Path(td) / "generated" / "plan_only"
            buf = io.StringIO()
            with mock.patch.dict(os.environ, env, clear=False), \
                    contextlib.redirect_stdout(buf):
                rc = main([
                    "full-train", "--gpu", "A100-P00", "--strategy", "gibbs",
                    "--seed", "43", "--out", str(out),
                ])
            self.assertEqual(rc, 0)
            self.assertFalse(out.exists())
            text = buf.getvalue()
            self.assertIn("PLAN_ONLY", text)
            self.assertIn("950", text)
            self.assertIn("actual_sdk_calls_this_release", text)

    def test_cli_blocks_unconfirmed_execution(self):
        from gpu_forecasting.cli import main

        with tempfile.TemporaryDirectory() as td:
            env = {"GPU_FORECASTING_RESULTS": td}
            out = Path(td) / "generated" / "blocked"
            buf = io.StringIO()
            with mock.patch.dict(os.environ, env, clear=False), \
                    contextlib.redirect_stdout(buf):
                rc = main([
                    "full-train", "--gpu", "A100-P00", "--strategy", "gibbs",
                    "--seed", "43", "--out", str(out), "--execute",
                ])
            self.assertEqual(rc, 3)
            self.assertFalse(out.exists())
            self.assertIn("i-understand-full-cost", buf.getvalue())


@unittest.skipUnless(ASSETS_PRESENT and TORCH_PRESENT, "research assembly assets or torch unavailable")
class SourceAnchoredFullTrainingRegressionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = resolve_research_root()
        cls.assembly = load_assembly()

    def _run(self, td, strategy, gpu, max_updates, provider="frozen"):
        out = Path(td) / f"{strategy}_{gpu}"
        return run_full_training(
            gpu=gpu, strategy=strategy, seed=43,
            research_root=self.root, output_dir=out,
            execute=True, confirm_token=DIAGNOSTIC_SLICE_TOKEN,
            diagnostic_slice=True, max_updates=max_updates,
            sa_provider=provider, anchor_mode="frozen_step0",
        ), out

    def test_six_gpu_gibbs_step_1_and_10_byte_exact(self):
        with tempfile.TemporaryDirectory() as td:
            for gpu in GPUS:
                with self.subTest(gpu=gpu):
                    result, out = self._run(td, "gibbs", gpu, 10)
                    self.assertEqual(result["status"], "PARTIAL_DIAGNOSTIC_SLICE")
                    self.assertEqual(result["sdk_calls"], 0)
                    self.assertEqual(result["classification"], "DIAGNOSTIC_SLICE_NOT_FORMAL_TRAINING")
                    for step in (1, 10):
                        cmp = compare_with_frozen_diagnostic(
                            out, self.assembly, self.root,
                            gpu=gpu, seed=43, strategy="gibbs", step=step,
                        )
                        self.assertEqual(cmp["classification"], "BYTE_EXACT", cmp)
                        for check in cmp["checks"]:
                            self.assertEqual(check["status"], "BYTE_EXACT", check)
                    # Step 10 checkpoint matches the frozen STEP_0010 parameters byte for byte.
                    frozen = torch.load(
                        self.root / "c5_d_c/results/training/S43/GIBBS_CD5"
                        / f"{gpu.split('-')[0].replace('P00', '')}/checkpoints/STEP_0010.pt",
                        map_location="cpu", weights_only=False,
                    )
                    local = torch.load(
                        out / "checkpoints/STEP_0010.pt",
                        map_location="cpu", weights_only=False,
                    )
                    for name in ("quadratic_coef", "linear_bias",
                                 "visible_condition_coef", "hidden_condition_coef"):
                        np.testing.assert_array_equal(
                            local["model_state"][name].numpy(),
                            frozen["model_state"][name].numpy(),
                        )

    def test_six_gpu_sa_step_1_byte_exact_without_sdk(self):
        with tempfile.TemporaryDirectory() as td:
            for gpu in GPUS:
                with self.subTest(gpu=gpu):
                    result, out = self._run(td, "sa", gpu, 1)
                    self.assertEqual(result["provider"], "frozen")
                    self.assertEqual(
                        result["provider_classification"],
                        "FROZEN_DIAGNOSTIC_SAMPLES_OFFLINE_ONLY",
                    )
                    self.assertEqual(result["sdk_calls"], 0)
                    cmp = compare_with_frozen_diagnostic(
                        out, self.assembly, self.root,
                        gpu=gpu, seed=43, strategy="sa", step=1,
                    )
                    self.assertEqual(cmp["classification"], "BYTE_EXACT", cmp)
                    for check in cmp["checks"]:
                        self.assertEqual(check["status"], "BYTE_EXACT", check)

    def test_assembly_and_protocol(self):
        self.assertEqual(self.assembly["schema"], ASSEMBLY_SCHEMA)
        self.assertEqual(self.assembly["n_assets"], len(self.assembly["assets"]))
        protocol = load_protocol(self.assembly, self.root)
        self.assertEqual(protocol["updates"], 950)
        self.assertEqual(protocol["batch_size"], 32)
        verified = verify_assembly(self.assembly, self.root)
        self.assertTrue(verified["all_pass"])
        self.assertEqual(verified["n_assets"], self.assembly["n_assets"])

    def test_no_internal_research_source_imported(self):
        before = set(sys.modules)
        with tempfile.TemporaryDirectory() as td:
            self._run(td, "gibbs", "A100-P00", 1)
        for name in ("c5dc", "p2b7a0", "p2b6a2", "b1r1"):
            self.assertNotIn(name, sys.modules)
        research_src = str((self.root / "c5_d_c/src").resolve())
        for name, mod in list(sys.modules.items()):
            if name.startswith("gpu_forecasting."):
                f = getattr(mod, "__file__", None)
                if f:
                    self.assertNotIn(research_src, str(Path(f).resolve()))
        self.assertIn("gpu_forecasting.full_training", sys.modules)


@unittest.skipUnless(ASSETS_PRESENT and TORCH_PRESENT, "research assembly assets or torch unavailable")
class CheckpointResumeAndMockTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = resolve_research_root()

    def test_sa_mock_continuous_and_resumed_are_identical(self):
        with tempfile.TemporaryDirectory() as td:
            common = dict(
                gpu="H800-P00", strategy="sa", seed=43, research_root=self.root,
                execute=True, confirm_token=DIAGNOSTIC_SLICE_TOKEN,
                diagnostic_slice=True, sa_provider="mock",
                anchor_mode="frozen_step0",
            )
            cont = Path(td) / "cont"
            split = Path(td) / "split"
            r1 = run_full_training(**common, output_dir=cont, max_updates=10)
            r2 = run_full_training(**common, output_dir=split, max_updates=5)
            r3 = run_full_training(**common, output_dir=split, max_updates=5, resume=True)
            self.assertEqual(r1["step"], 10)
            self.assertEqual(r3["step"], 10)
            self.assertEqual(r3["resumed_from_step"], 5)
            self.assertEqual(r1["sdk_calls"], 0)
            self.assertEqual(r1["provider_classification"], "MOCK_VISIBLE_RB_NOT_REAL_SA")
            a = torch.load(cont / "checkpoints/latest.pt", map_location="cpu", weights_only=False)
            b = torch.load(split / "checkpoints/latest.pt", map_location="cpu", weights_only=False)
            self.assertEqual(a["param_sha256"], b["param_sha256"])
            for name in ("quadratic_coef", "linear_bias",
                         "visible_condition_coef", "hidden_condition_coef"):
                np.testing.assert_array_equal(
                    a["model_state"][name].numpy(),
                    b["model_state"][name].numpy(),
                )

    def test_gibbs_resume_restores_rng_and_parameters(self):
        with tempfile.TemporaryDirectory() as td:
            common = dict(
                gpu="A100-P00", strategy="gibbs", seed=43,
                research_root=self.root, execute=True,
                confirm_token=DIAGNOSTIC_SLICE_TOKEN,
                diagnostic_slice=True, anchor_mode="frozen_step0",
            )
            cont = Path(td) / "cont"
            split = Path(td) / "split"
            run_full_training(**common, output_dir=cont, max_updates=4)
            run_full_training(**common, output_dir=split, max_updates=2)
            run_full_training(**common, output_dir=split, max_updates=2, resume=True)
            a = torch.load(cont / "checkpoints/latest.pt", map_location="cpu", weights_only=False)
            b = torch.load(split / "checkpoints/latest.pt", map_location="cpu", weights_only=False)
            self.assertEqual(a["param_sha256"], b["param_sha256"])
            self.assertEqual(int(a["step"]), 4)
            self.assertEqual(int(b["step"]), 4)
            for name in ("quadratic_coef", "linear_bias",
                         "visible_condition_coef", "hidden_condition_coef"):
                np.testing.assert_array_equal(
                    a["model_state"][name].numpy(),
                    b["model_state"][name].numpy(),
                )


@unittest.skipUnless((ROOT / "assets/internal_asset_verification.json").is_file(),
                     "internal asset registry not included")
class AssetVerificationManifestTest(unittest.TestCase):
    def test_internal_registry_verification_manifest(self):
        p = ROOT / "assets/internal_asset_verification.json"
        self.assertTrue(p.is_file())
        data = json.loads(p.read_text(encoding="utf-8"))
        self.assertEqual(data["n_registered_internal_assets"], 133)
        self.assertEqual(data["n_verified"], 133)
        self.assertTrue(data["all_pass"])
        self.assertEqual(data["n_missing"], 0)
        self.assertEqual(data["n_size_mismatch"], 0)
        self.assertEqual(data["n_sha256_mismatch"], 0)
        self.assertEqual(data["prediction_inventory_count"], 3)
        self.assertFalse(
            any(e.get("is_raw_prediction_file") for e in data["assets"]
                if e["asset_type"] == "RAW_PREDICTION_INVENTORY")
        )

    @unittest.skipUnless((ROOT / "results/frozen").is_dir(),
                         "frozen result package not included")
    def test_frozen_evidence_preserved(self):
        frozen = ROOT / "results/frozen"
        files = [p for p in frozen.rglob("*") if p.is_file()]
        manifest = json.loads((ROOT / "results/manifest.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(files), 90)
        self.assertEqual(len(files), manifest["n_files"])


if __name__ == "__main__":
    unittest.main()
