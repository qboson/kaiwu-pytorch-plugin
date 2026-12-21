"""Prediction rescoring gates: manifest, SHA256, coverage, sample budget, QAC/joint, and read-only protection.

These tests construct small prediction directories directly, without training models, calling SA, or writing frozen results.
"""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from gpu_forecasting.calibration import QAC_NODES
from gpu_forecasting.cli import _score_prediction_dir, main
from gpu_forecasting.io import sha256_file

GPU = "A100-P00"
SAMPLES = 64
HORIZONS = 4


def _run_cli(argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        try:
            code = main(argv)
        except SystemExit as exc:
            code = int(exc.code)
    return code, out.getvalue()


def _write_prediction_file(
    directory: Path, origin: int, *, samples: int, anchor: float, seed: int
) -> str:
    rng = np.random.default_rng(seed)
    values = float(anchor) + rng.normal(0.0, 5.0, size=(samples, HORIZONS))
    bits = rng.integers(0, 2, size=(samples, 28)).astype(np.int8)
    codes = rng.integers(0, 128, size=(samples, 4)).astype(np.int16)
    name = f"ORIGIN_{int(origin):06d}.npz"
    np.savez_compressed(
        directory / name,
        values=values.astype(np.float32),
        bits=bits,
        codes=codes,
        origin=np.asarray([int(origin)]),
        anchor=np.asarray([float(anchor)]),
    )
    return name


def _index_entry(directory: Path, name: str, origin: int, samples: int) -> dict:
    path = directory / name
    return {
        "origin": int(origin),
        "file": name,
        "samples": int(samples),
        "sha256": sha256_file(path),
        "size_bytes": int(path.stat().st_size),
    }


def _write_predictions(
    directory: Path,
    origins,
    *,
    samples: int = SAMPLES,
    backend: str = "gibbs",
    anchors=None,
) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    origins = [int(o) for o in origins]
    if anchors is None:
        anchors = [100.0 + i for i in range(len(origins))]
    index = []
    for i, origin in enumerate(origins):
        name = _write_prediction_file(
            directory, origin, samples=samples, anchor=float(anchors[i]), seed=origin
        )
        index.append(_index_entry(directory, name, origin, samples))
    meta = {
        "schema": "GPU_FORECASTING_PREDICTION_RUN_V2",
        "created_utc": "2026-12-12T00:00:00+00:00",
        "backend": backend,
        "gpu": GPU,
        "n_origins": len(origins),
        "samples_per_origin": int(samples),
        "coverage": {
            "input_origins": len(origins),
            "completed_origins": len(origins),
            "coverage_status": "FULL",
            "claims_full_coverage": True,
        },
        "index": index,
    }
    (directory / "PREDICTION_RUN.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return meta


def _write_labels(path: Path, origins, *, anchors=None, threshold=None, support=None) -> dict:
    origins = np.asarray([int(o) for o in origins], dtype=np.int64)
    rng = np.random.default_rng(12345)
    y = 100.0 + rng.normal(0.0, 6.0, size=(origins.size, HORIZONS))
    payload = {"origins": origins, "y": y}
    if anchors is not None:
        payload["anchors"] = np.asarray(anchors, dtype=np.float64)
    if threshold is not None:
        payload["high_threshold"] = np.asarray([float(threshold)])
    if support is not None:
        payload["support"] = np.asarray(support, dtype=np.float64)
    np.savez_compressed(path, **payload)
    return payload


def _write_identity_qac(path: Path) -> None:
    record = {
        "values": list(QAC_NODES),
        "nodes": list(QAC_NODES),
        "endpoints_pinned": True,
        "monotone": True,
    }
    payload = {
        "algorithm": "QAC_V1",
        "maps": {
            "B": {GPU: dict(record, backend="B", gpu=GPU)},
            "F": {GPU: dict(record, backend="F", gpu=GPU)},
        },
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


class ScoringGateTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.pred = self.root / "pred"
        self.support = self.root / "support.npy"
        np.save(self.support, np.linspace(50.0, 200.0, 16))
        self.qac = self.root / "qac.json"
        _write_identity_qac(self.qac)
        self.labels = self.root / "labels.npz"

    def tearDown(self):
        self.tmp.cleanup()

    def test_full_coverage_and_full_metric_set(self):
        _write_predictions(self.pred, [100, 101, 102], anchors=[100.0, 101.0, 102.0])
        _write_labels(
            self.labels, [100, 101, 102],
            anchors=[100.0, 101.0, 102.0], threshold=120.0,
        )
        out = self.root / "out"
        summary = _score_prediction_dir(
            self.pred, self.labels, out,
            support_path=self.support, qac_maps_path=self.qac, high_threshold=120.0,
        )
        self.assertEqual(summary["coverage"]["coverage_status"], "FULL")
        self.assertTrue(summary["coverage"]["claims_full_coverage"])
        self.assertEqual(summary["coverage"]["scored_origins"], 3)
        self.assertEqual(summary["n_origins"], 3)
        self.assertEqual(summary["metrics_native"]["status"], "SCORED")
        self.assertEqual(summary["metrics_grid"]["status"], "SCORED")
        self.assertEqual(summary["metrics_qac_native"]["status"], "SCORED")
        self.assertEqual(summary["metrics_qac_grid"]["status"], "SCORED")
        self.assertEqual(summary["joint"]["status"], "SCORED")
        self.assertEqual(summary["qac"]["joint_status"],
                         "N/A_JOINT_DISTRIBUTION_NOT_ESTABLISHED")
        for key in ("crps", "mae", "rmse", "pinball90", "pinball95",
                    "pinball99", "picp80", "width80", "is80", "coverage99_upper"):
            self.assertIn(key, summary["metrics_native"])
        self.assertTrue(summary["all_pass"])
        gates = {g["name"]: g["status"] for g in summary["gates"]}
        self.assertEqual(gates["support_grid"], "PASS")
        self.assertEqual(gates["qac_maps"], "PASS")
        self.assertEqual(gates["joint_threshold"], "PASS")
        self.assertTrue((out / "RESCORE_SUMMARY.json").is_file())
        self.assertTrue((out / "RESCORE_PER_ORIGIN.csv").is_file())

    def test_missing_threshold_fails_joint_gate_explicitly(self):
        _write_predictions(self.pred, [100], anchors=[100.0])
        _write_labels(self.labels, [100], anchors=[100.0])
        summary = _score_prediction_dir(
            self.pred, self.labels, self.root / "out",
            support_path=self.support, qac_maps_path=self.qac,
        )
        self.assertEqual(summary["joint"]["status"], "NOT_SCORED_NO_HIGH_THRESHOLD")
        self.assertFalse(summary["joint"]["counts_as_pass"])
        self.assertFalse(summary["all_pass"])
        gates = {g["name"]: g["status"] for g in summary["gates"]}
        self.assertEqual(gates["joint_threshold"], "FAIL")

    def test_partial_explicit_is_not_reported_as_all_pass(self):
        _write_predictions(self.pred, [100], anchors=[100.0])
        _write_labels(self.labels, [100, 101], anchors=[100.0, 101.0], threshold=120.0)
        summary = _score_prediction_dir(
            self.pred, self.labels, self.root / "partial",
            high_threshold=120.0, allow_partial=True,
        )
        self.assertEqual(summary["coverage"]["coverage_status"], "PARTIAL_EXPLICIT")
        self.assertFalse(summary["coverage"]["claims_full_coverage"])
        self.assertFalse(summary["all_pass"])
        gates = {g["name"]: g["status"] for g in summary["gates"]}
        self.assertEqual(gates["origin_coverage"], "FAIL")

    def test_nonfinite_label_anchor_is_rejected(self):
        _write_predictions(self.pred, [100], anchors=[100.0])
        _write_labels(self.labels, [100], anchors=[np.nan], threshold=120.0)
        with self.assertRaisesRegex(ValueError, "non-finite"):
            _score_prediction_dir(
                self.pred, self.labels, self.root / "out", high_threshold=120.0,
            )

    def test_missing_manifest_fails(self):
        self.pred.mkdir()
        _write_prediction_file(self.pred, 100, samples=SAMPLES, anchor=100.0, seed=1)
        _write_labels(self.labels, [100], anchors=[100.0])
        with self.assertRaisesRegex(ValueError, "manifest"):
            _score_prediction_dir(self.pred, self.labels, self.root / "out")

    def test_tampered_file_sha_fails(self):
        _write_predictions(self.pred, [100])
        _write_labels(self.labels, [100], anchors=[100.0])
        # Tamper with values while keeping the old manifest SHA256.
        name = "ORIGIN_000100.npz"
        with np.load(self.pred / name, allow_pickle=False) as z:
            payload = {k: np.asarray(z[k]) for k in z.files}
        payload["values"] = payload["values"] + 1.0
        np.savez_compressed(self.pred / name, **payload)
        with self.assertRaisesRegex(ValueError, "SHA256"):
            _score_prediction_dir(self.pred, self.labels, self.root / "out")

    def test_duplicate_manifest_origin_fails(self):
        _write_predictions(self.pred, [100])
        meta = json.loads((self.pred / "PREDICTION_RUN.json").read_text())
        meta["index"].append(dict(meta["index"][0]))
        meta["n_origins"] = 2
        (self.pred / "PREDICTION_RUN.json").write_text(json.dumps(meta))
        _write_labels(self.labels, [100], anchors=[100.0])
        with self.assertRaisesRegex(ValueError, "duplicate Origin"):
            _score_prediction_dir(self.pred, self.labels, self.root / "out")

    def test_label_extra_origin_fails(self):
        _write_predictions(self.pred, [100, 101])
        _write_labels(self.labels, [101, 102])
        with self.assertRaisesRegex(ValueError, "not in the labels"):
            _score_prediction_dir(self.pred, self.labels, self.root / "out")

    def test_missing_label_origin_requires_explicit_partial(self):
        _write_predictions(self.pred, [100, 101])
        _write_labels(self.labels, [100, 101, 102])
        with self.assertRaisesRegex(ValueError, "cover only"):
            _score_prediction_dir(self.pred, self.labels, self.root / "out")
        summary = _score_prediction_dir(
            self.pred, self.labels, self.root / "partial", allow_partial=True
        )
        self.assertEqual(summary["coverage"]["coverage_status"], "PARTIAL_EXPLICIT")
        self.assertFalse(summary["coverage"]["claims_full_coverage"])
        self.assertEqual(summary["coverage"]["missing_origins"], 1)
        self.assertEqual(summary["coverage"]["scored_origins"], 2)

    def test_wrong_sample_count_fails(self):
        _write_predictions(self.pred, [100], samples=SAMPLES)
        _write_labels(self.labels, [100], anchors=[100.0])
        name = "ORIGIN_000100.npz"
        _write_prediction_file(self.pred, 100, samples=SAMPLES // 2,
                               anchor=100.0, seed=99)
        meta = json.loads((self.pred / "PREDICTION_RUN.json").read_text())
        meta["index"][0]["sha256"] = sha256_file(self.pred / name)
        meta["index"][0]["samples"] = SAMPLES
        (self.pred / "PREDICTION_RUN.json").write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError, "values shape"):
            _score_prediction_dir(self.pred, self.labels, self.root / "out")

    def test_command_evaluate_manifest_failure_is_explicit(self):
        results = self.root / "results"
        (results / "frozen" / "EXP-05").mkdir(parents=True)
        (results / "manifest.json").write_text(json.dumps({
            "files": [{"path": "missing.bin", "sha256": "0" * 64}],
        }))
        _write_predictions(self.pred, [100])
        _write_labels(self.labels, [100], anchors=[100.0])
        code, text = _run_cli([
            "evaluate", "--execute", "--results-root", str(results),
            "--out", str(results / "generated" / "evaluate"),
            "--predictions", str(self.pred), "--labels", str(self.labels),
        ])
        self.assertEqual(code, 1, text)
        run = json.loads(
            (results / "generated" / "evaluate" / "EVALUATION_RUN.json").read_text()
        )
        self.assertFalse(run["all_pass"])
        self.assertEqual(run["manifest_check"]["status"], "FAIL")
        self.assertGreater(run["manifest_check"]["n_problems"], 0)

    def test_command_evaluate_refuses_frozen_output(self):
        results = self.root / "results"
        (results / "frozen" / "EXP-05").mkdir(parents=True)
        frozen_out = results / "frozen" / "EXP-05" / "evil"
        code, text = _run_cli([
            "evaluate", "--execute", "--results-root", str(results),
            "--out", str(frozen_out),
        ])
        self.assertEqual(code, 1, text)
        self.assertFalse(frozen_out.exists())

    def test_full_reports_actual_coverage_and_partial_is_not_full(self):
        results = self.root / "results"
        out = results / "generated" / "full"
        meta_full = {
            "n_origins": 2,
            "coverage": {
                "input_origins": 2, "completed_origins": 2,
                "coverage_status": "FULL", "claims_full_coverage": True,
                "partial_reason": None,
            },
        }
        with mock.patch("gpu_forecasting.cli._predict_origins", return_value=meta_full):
            code, text = _run_cli([
                "reproduce", "--level", "full", "--execute", "--i-understand-cost",
                "--results-root", str(results), "--out", str(out),
                "--data", "x", "--model", "x", "--codec", "x",
            ])
        self.assertEqual(code, 0, text)
        payload = json.loads((out / "REPRODUCTION_FULL.json").read_text())
        self.assertEqual(payload["status"], "FULL_COVERAGE")
        self.assertTrue(payload["claims_full_coverage"])
        self.assertEqual(payload["coverage"]["completed_origins"], 2)

        meta_partial = {
            "n_origins": 1,
            "coverage": {
                "input_origins": 2, "completed_origins": 1,
                "coverage_status": "PARTIAL_EXPLICIT", "claims_full_coverage": False,
                "partial_reason": "max_origins",
            },
        }
        with mock.patch("gpu_forecasting.cli._predict_origins", return_value=meta_partial):
            code, text = _run_cli([
                "reproduce", "--level", "full", "--execute", "--i-understand-cost",
                "--results-root", str(results), "--out", str(out),
                "--data", "x", "--model", "x", "--codec", "x", "--max-origins", "1",
            ])
        self.assertEqual(code, 1, text)
        payload = json.loads((out / "REPRODUCTION_FULL.json").read_text())
        self.assertEqual(payload["status"], "PARTIAL_EXPLICIT_NOT_FULL")
        self.assertFalse(payload["claims_full_coverage"])
        with mock.patch("gpu_forecasting.cli._predict_origins", return_value=meta_partial):
            code, text = _run_cli([
                "reproduce", "--level", "full", "--execute", "--i-understand-cost",
                "--results-root", str(results), "--out", str(out), "--allow-partial",
                "--data", "x", "--model", "x", "--codec", "x", "--max-origins", "1",
            ])
        self.assertEqual(code, 0, text)
        payload = json.loads((out / "REPRODUCTION_FULL.json").read_text())
        self.assertEqual(payload["status"], "PARTIAL_EXPLICIT_NOT_FULL")
        self.assertFalse(payload["claims_full_coverage"])


if __name__ == "__main__":
    unittest.main()
