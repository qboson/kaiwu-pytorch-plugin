"""End-to-end test: Mock ``kaiwu`` through the real CLI ``_sa_solver()`` factory path.

The tests do not inject an adapter directly into the forecasting layer; instead:

1. Install Mock ``kaiwu`` / ``kaiwu.sampler`` in ``sys.modules``;
2. Make the real backend module's version probe ``_kaiwu_version`` return 1.4.4;
3. Call the real CLI: ``predict --backend sa --allow-sdk --execute`` and
   ``train --backend sa --allow-sdk --execute``;
4. Verify the default factory indeed wraps ``KaiwuSDKBackend.solve`` into an
   adapter with ``sample_condition``, with identity of the real SDK rather
   than an external plugin.

Coverage requirements: 64 calls per Origin, all frozen seeds, 37 spins,
28 visible bits, 2048×4 predictions, CLI result files, one training parameter
update, failure status, and counters.
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from gpu_forecasting.cli import _sa_solver, load_config, main
from gpu_forecasting.crbm import initialise_crbm
from gpu_forecasting.seeds import sa_training_seed, sdk_seed

ROOT = Path(__file__).resolve().parents[1]
CODEC = ROOT / "assets" / "codecs" / "A100" / "DDA_H_V1.npz"
GPU = "A100-P00"
TRAINING_SEED = 42
INFERENCE_SEED = 42
CONDITION_DIM = 227
_MISSING = object()


def _fake_kaiwu_modules(state):
    class FakeSampler:
        def __init__(self, **kwargs):
            self.kwargs = dict(kwargs)
            state["constructors"].append(self.kwargs)

        def solve(self, J, negtail_flip=True, sort_solutions=True):
            matrix = np.asarray(J, dtype=np.float64)
            state["solves"].append({
                "rand_seed": int(self.kwargs["rand_seed"]),
                "J_shape": list(matrix.shape),
                "negtail_flip": negtail_flip,
                "sort_solutions": sort_solutions,
                "J_symmetric": bool(np.array_equal(matrix, matrix.T)),
            })
            if state["fail_solve"]:
                raise RuntimeError("mock Kaiwu solver failure")
            rng = np.random.default_rng(int(self.kwargs["rand_seed"]))
            spins = (rng.integers(0, 2, size=(32, matrix.shape[0])) * 2 - 1).astype(np.float64)
            spins[:, -1] = 1.0  # The frozen auxiliary spin must be +1
            state["output_shapes"].append(list(spins.shape))
            return spins

    kaiwu = types.ModuleType("kaiwu")
    kaiwu.__path__ = []
    sampler = types.ModuleType("kaiwu.sampler")
    sampler.SimulatedAnnealingSampler = FakeSampler
    kaiwu.sampler = sampler
    return kaiwu, sampler


@contextlib.contextmanager
def fake_kaiwu(*, fail_solve: bool = False):
    state = {
        "constructors": [],
        "solves": [],
        "output_shapes": [],
        "fail_solve": fail_solve,
    }
    kaiwu, sampler = _fake_kaiwu_modules(state)
    # Do not use patch.dict(sys.modules): on exit it clears and restores the
    # entire table, deleting modules imported inside the context from
    # sys.modules and causing later tests to see stale package attributes.
    # Here only the two mock modules are inserted/removed, leaving the rest of
    # the module table unchanged.
    previous = {
        key: sys.modules.get(key, _MISSING)
        for key in ("kaiwu", "kaiwu.sampler")
    }
    sys.modules["kaiwu"] = kaiwu
    sys.modules["kaiwu.sampler"] = sampler
    try:
        with mock.patch(
            "gpu_forecasting.samplers.kaiwu_sa._kaiwu_version",
            return_value="1.4.4",
        ):
            yield state
    finally:
        for key, value in previous.items():
            if value is _MISSING:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = value


def _run_cli(argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        try:
            code = main(argv)
        except SystemExit as exc:
            code = int(exc.code)
    return code, out.getvalue()


@unittest.skipUnless(CODEC.is_file(), "A100 codec asset unavailable")
class MockKaiwuCLITest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        rng = np.random.default_rng(7)
        self.n_pred = 2
        self.origins = np.arange(47, 47 + self.n_pred, dtype=np.int64)
        self.conditions = rng.normal(0.0, 0.1, size=(self.n_pred, CONDITION_DIM))
        anchors = np.full(self.n_pred, 2500.0)
        targets = anchors[:, None] + np.zeros((self.n_pred, 4))
        self.data = self.dir / "PRED_BUNDLE.npz"
        np.savez_compressed(
            self.data,
            gpu=np.asarray([GPU]),
            origins=self.origins,
            conditions=self.conditions,
            targets=targets,
            anchors=anchors,
        )
        self.model = self.dir / "MODEL.npz"
        initialise_crbm(CONDITION_DIM, seed=42).save(self.model)

        n_train = 32
        train_origins = np.arange(47, 47 + n_train, dtype=np.int64)
        self.train_conditions = rng.normal(0.0, 0.1, size=(n_train, CONDITION_DIM))
        train_anchors = np.full(n_train, 2500.0)
        self.train_data = self.dir / "TRAIN_BUNDLE.npz"
        np.savez_compressed(
            self.train_data,
            gpu=np.asarray([GPU]),
            origins=train_origins,
            conditions=self.train_conditions,
            targets=train_anchors[:, None] + np.zeros((n_train, 4)),
            anchors=train_anchors,
        )

    def tearDown(self):
        self.tmp.cleanup()

    def test_predict_default_sdk_factory_is_end_to_end(self):
        out = self.dir / "pred"
        with fake_kaiwu() as state:
            code, text = _run_cli([
                "predict", "--data", str(self.data), "--model", str(self.model),
                "--codec", str(CODEC), "--out", str(out), "--backend", "sa",
                "--max-origins", str(self.n_pred), "--execute", "--allow-sdk",
            ])
        self.assertEqual(code, 0, text)
        # 2 Origins × 64 calls = 128; 32 samples per call = 4096.
        self.assertEqual(len(state["solves"]), self.n_pred * 64)
        self.assertTrue(all(s["J_shape"] == [37, 37] for s in state["solves"]))
        self.assertTrue(all(shape == [32, 37] for shape in state["output_shapes"]))
        expected_seeds = [
            sdk_seed(GPU, TRAINING_SEED, INFERENCE_SEED, int(origin), call)
            for origin in self.origins
            for call in range(64)
        ]
        self.assertEqual([s["rand_seed"] for s in state["solves"]], expected_seeds)
        for kwargs in state["constructors"]:
            self.assertEqual(kwargs["initial_temperature"], 1.0)
            self.assertEqual(kwargs["alpha"], 0.5)
            self.assertEqual(kwargs["cutoff_temperature"], 0.50000000005)
            self.assertEqual(kwargs["iterations_per_t"], 256)
            self.assertEqual(kwargs["size_limit"], 32)
            self.assertEqual(kwargs["process_num"], 32)
            self.assertFalse(kwargs["flag_evolution_history"])
            self.assertFalse(kwargs["verbose"])
        for s in state["solves"]:
            self.assertFalse(s["negtail_flip"])
            self.assertFalse(s["sort_solutions"])
            self.assertTrue(s["J_symmetric"])

        meta = json.loads((out / "PREDICTION_RUN.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["backend"], "sa")
        self.assertEqual(meta["n_origins"], self.n_pred)
        self.assertEqual(meta["sa_solver"]["identity"], "KAIWU_SDK_SIMULATED_ANNEALING")
        self.assertEqual(meta["sa_solver"]["backend_name"],
                         "kaiwu.sampler.SimulatedAnnealingSampler")
        self.assertEqual(meta["sa_solver"]["calls"], self.n_pred * 64)
        self.assertEqual(meta["sa_solver"]["samples"], self.n_pred * 64 * 32)
        self.assertEqual(meta["sa_solver"]["failures"], 0)
        self.assertEqual(meta["samples_per_origin"], 2048)
        self.assertEqual(meta["coverage"]["coverage_status"], "FULL")
        self.assertTrue(meta["coverage"]["claims_full_coverage"])
        self.assertEqual(meta["sa_solver"]["solver_classification"],
                         "MOCK_OR_IN_MEMORY_KAIWU_MODULE")
        for i, origin in enumerate(self.origins):
            record = meta["index"][i]
            self.assertEqual(record["origin"], int(origin))
            self.assertEqual(record["samples"], 2048)
            self.assertTrue(record["sha256"])
            self.assertEqual(record["sha256"],
                             __import__("hashlib").sha256(
                                 (out / record["file"]).read_bytes()
                             ).hexdigest())
            self.assertEqual(record["solver_identity"], "KAIWU_SDK_SIMULATED_ANNEALING")
            with np.load(out / record["file"], allow_pickle=False) as z:
                self.assertEqual(z["values"].shape, (2048, 4))
                self.assertEqual(z["bits"].shape, (2048, 28))
                self.assertEqual(z["codes"].shape, (2048, 4))

    def test_train_default_sdk_factory_is_one_update(self):
        model_out = self.dir / "trained.npz"
        with fake_kaiwu() as state:
            code, text = _run_cli([
                "train", "--data", str(self.train_data), "--codec", str(CODEC),
                "--backend", "sa", "--gpu", GPU, "--epochs", "1", "--batch-size", "32",
                "--seed", str(TRAINING_SEED), "--model-out", str(model_out),
                "--execute", "--allow-sdk",
            ])
        self.assertEqual(code, 0, text)
        self.assertEqual(len(state["solves"]), 32)
        expected_seeds = [
            sa_training_seed(GPU, "SA256_N32_VISIBLE_RB", TRAINING_SEED, 1, i)
            for i in range(32)
        ]
        self.assertEqual([s["rand_seed"] for s in state["solves"]], expected_seeds)
        self.assertTrue(all(s["J_shape"] == [37, 37] for s in state["solves"]))
        self.assertTrue(all(shape == [32, 37] for shape in state["output_shapes"]))
        self.assertTrue(model_out.is_file())
        meta = json.loads(model_out.with_suffix(".training.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["backend"], "sa")
        self.assertEqual(meta["history"]["n_steps"], 1)
        self.assertEqual(len(meta["history"]["history"]), 1)
        self.assertEqual(meta["history"]["history"][0]["steps"], 1)
        self.assertEqual(meta["history"]["sa_calls"], 32)
        self.assertEqual(meta["sa_training_config"]["samples_per_condition"], 32)
        self.assertEqual(meta["sa_training_config"]["calls_per_condition"], 1)

    def test_solver_failure_is_explicit_and_counted(self):
        cfg = load_config()
        with fake_kaiwu(fail_solve=True) as state:
            solver = _sa_solver(cfg["sa"], allow_sdk=True, purpose="inference")
            self.assertEqual(solver.identity, "KAIWU_SDK_SIMULATED_ANNEALING")
            model = initialise_crbm(CONDITION_DIM, seed=42)
            from gpu_forecasting.samplers.kaiwu_sa import SAError

            with self.assertRaises(SAError):
                solver.sample_condition(
                    model, self.conditions[0], seed=INFERENCE_SEED, gpu=GPU,
                    training_seed=TRAINING_SEED, origin=int(self.origins[0]),
                )
            self.assertEqual(solver.calls, 1)
            self.assertEqual(solver.failures, 1)
            self.assertEqual(solver.samples, 0)

    def test_cli_reports_failure_status_without_writing_result(self):
        out = self.dir / "failed_pred"
        with fake_kaiwu(fail_solve=True):
            code, text = _run_cli([
                "predict", "--data", str(self.data), "--model", str(self.model),
                "--codec", str(CODEC), "--out", str(out), "--backend", "sa",
                "--max-origins", "1", "--execute", "--allow-sdk",
            ])
        self.assertEqual(code, 1)
        self.assertIn("[FAIL]", text)
        self.assertIn("mock Kaiwu solver failure", text)
        self.assertFalse((out / "PREDICTION_RUN.json").is_file())


if __name__ == "__main__":
    unittest.main()
