"""Output protection negative tests: seven commands must not overwrite read-only frozen/assets/raw results.

Covers:
* New outputs from train / calibrate / frozen-replay / full-train / predict must not be written to ``results/frozen`` or ``assets``;
* New outputs within the results root may only be located under ``results/generated``;
* Formal evidence outputs from evaluate / reproduce must be under generated;
* Explicit outputs outside generated or the results root remain writable (without harming customer directories).
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from gpu_forecasting.cli import _guard_output_path, main
from gpu_forecasting.crbm import initialise_crbm

ROOT = Path(__file__).resolve().parents[1]
CODEC = ROOT / "assets" / "codecs" / "A100" / "DDA_H_V1.npz"
GPU = "A100-P00"
CONDITION_DIM = 227


def _run_cli(argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        try:
            code = main(argv)
        except SystemExit as exc:
            code = int(exc.code)
    return code, out.getvalue()


@unittest.skipUnless(CODEC.is_file(), "A100 codec asset unavailable")
class OutputProtectionTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.results = self.root / "results"
        self.assets = self.root / "assets"
        (self.results / "frozen" / "EXP-05").mkdir(parents=True)
        (self.results / "generated").mkdir(parents=True)
        (self.assets / "codecs").mkdir(parents=True)
        (self.assets / "registry.json").write_text("{}", encoding="utf-8")
        self.pit = self.root / "pit.json"
        rng = np.random.default_rng(3)
        f_less = rng.uniform(0.0, 0.9, size=1200)
        jump = rng.uniform(0.01, 0.09, size=1200)
        self.pit.write_text(
            json.dumps({"f_less": f_less.tolist(), "jump": jump.tolist()}),
            encoding="utf-8",
        )
        self.bundle = self.root / "bundle.npz"
        n = 2
        np.savez_compressed(
            self.bundle,
            gpu=np.asarray([GPU]),
            origins=np.arange(47, 47 + n),
            conditions=rng.normal(0.0, 0.1, size=(n, CONDITION_DIM)),
            anchors=np.full(n, 2500.0),
            targets=np.full((n, 4), 2500.0),
        )
        self.model = self.root / "model.npz"
        initialise_crbm(CONDITION_DIM, seed=42).save(self.model)
        self.env = mock.patch.dict(os.environ, {
            "GPU_FORECASTING_RESULTS": str(self.results),
            "GPU_FORECASTING_ASSETS": str(self.assets),
        })
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def test_guard_accepts_generated_and_external_paths(self):
        generated = _guard_output_path(
            self.results / "generated" / "x.json",
            results_dir=self.results, assets_dir=self.assets,
        )
        external = _guard_output_path(
            self.root / "outside" / "x.json",
            results_dir=self.results, assets_dir=self.assets,
        )
        self.assertIn("generated", str(generated))
        self.assertTrue(str(external).startswith(str(self.root)))

    def test_guard_rejects_frozen_and_assets(self):
        for path, pattern in (
            (self.results / "frozen" / "x.json", "read-only frozen results"),
            (self.assets / "codecs" / "x.npz", "read-only assets"),
        ):
            with self.assertRaisesRegex(ValueError, pattern):
                _guard_output_path(
                    path, results_dir=self.results, assets_dir=self.assets,
                )

    def test_train_refuses_frozen_output(self):
        target = self.results / "frozen" / "EVIL_MODEL.npz"
        code, text = _run_cli([
            "train", "--backend", "gibbs", "--data", str(self.bundle),
            "--codec", str(CODEC), "--epochs", "1", "--batch-size", "32",
            "--model-out", str(target), "--execute",
        ])
        self.assertEqual(code, 1, text)
        self.assertFalse(target.exists())
        self.assertFalse(target.with_suffix(".training.json").exists())

    def test_train_refuses_assets_output(self):
        target = self.assets / "codecs" / "EVIL_MODEL.npz"
        code, text = _run_cli([
            "train", "--backend", "gibbs", "--data", str(self.bundle),
            "--codec", str(CODEC), "--epochs", "1", "--batch-size", "32",
            "--model-out", str(target), "--execute",
        ])
        self.assertEqual(code, 1, text)
        self.assertFalse(target.exists())

    def test_calibrate_refuses_frozen_and_assets(self):
        for target in (
            self.results / "frozen" / "EVIL_QAC.json",
            self.assets / "EVIL_QAC.json",
        ):
            code, text = _run_cli([
                "calibrate", "--input", str(self.pit), "--out", str(target),
                "--execute",
            ])
            self.assertEqual(code, 1, text)
            self.assertFalse(target.exists())

    def test_calibrate_allows_generated_and_external(self):
        for target in (
            self.results / "generated" / "qac.json",
            self.root / "outside" / "qac.json",
        ):
            code, text = _run_cli([
                "calibrate", "--input", str(self.pit), "--out", str(target),
                "--execute",
            ])
            self.assertEqual(code, 0, text)
            self.assertTrue(target.is_file())

    def test_frozen_replay_refuses_frozen_and_assets(self):
        for target in (
            self.results / "frozen" / "EVIL_REPLAY.json",
            self.assets / "EVIL_REPLAY.json",
        ):
            code, text = _run_cli([
                "frozen-replay", "--run-dir", str(self.root / "run"),
                "--derived-dir", str(self.root / "derived"), "--strategy", "gibbs",
                "--out", str(target), "--execute",
            ])
            self.assertEqual(code, 1, text)
            self.assertFalse(target.exists())

    def test_frozen_replay_allows_generated(self):
        target = self.results / "generated" / "replay.json"
        with mock.patch(
            "gpu_forecasting.frozen_training.run_frozen_replay",
            return_value={"classification": "BYTE_EXACT", "steps": []},
        ):
            code, text = _run_cli([
                "frozen-replay", "--run-dir", str(self.root / "run"),
                "--derived-dir", str(self.root / "derived"), "--strategy", "gibbs",
                "--out", str(target), "--execute",
            ])
        self.assertEqual(code, 0, text)
        self.assertTrue(target.is_file())

    def test_full_train_refuses_frozen_and_assets(self):
        for target in (
            self.results / "frozen" / "EVIL_FULL_TRAIN",
            self.assets / "EVIL_FULL_TRAIN",
        ):
            code, text = _run_cli([
                "full-train", "--gpu", GPU, "--strategy", "gibbs",
                "--seed", "43", "--out", str(target),
            ])
            self.assertEqual(code, 1, text)
            self.assertFalse(target.exists())

    def test_predict_refuses_frozen_and_assets(self):
        for target in (
            self.results / "frozen" / "EVIL_PRED",
            self.assets / "EVIL_PRED",
        ):
            code, text = _run_cli([
                "predict", "--backend", "gibbs", "--gpu", GPU,
                "--data", str(self.bundle), "--model", str(self.model),
                "--codec", str(CODEC), "--max-origins", "1",
                "--out", str(target), "--execute",
            ])
            self.assertEqual(code, 1, text)
            self.assertFalse(target.exists())

    def test_evaluate_and_reproduce_refuse_assets_output(self):
        target = self.assets / "EVIL_EVAL"
        code, text = _run_cli([
            "evaluate", "--execute", "--results-root", str(self.results),
            "--out", str(target),
        ])
        self.assertEqual(code, 1, text)
        self.assertFalse(target.exists())
        target2 = self.assets / "EVIL_REPRO"
        code, text = _run_cli([
            "reproduce", "--level", "aggregate", "--results-root", str(self.results),
            "--out", str(target2),
        ])
        self.assertEqual(code, 1, text)
        self.assertFalse(target2.exists())


if __name__ == "__main__":
    unittest.main()
