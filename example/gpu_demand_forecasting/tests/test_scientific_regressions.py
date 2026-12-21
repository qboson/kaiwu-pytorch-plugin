"""Locking regression tests for scientific implementation fixes (offline, fast).

Covers six confirmed defect classes and adjacent semantics:

1. Visible-RB negative-phase hidden condition field mis-broadcast along the sample dimension;
2. SA inference confuses 36-dimensional joint samples with 28-dimensional visible samples;
3. SA config dict/object mixing and training/inference budget mixing;
4. Exact-IID drops the shared hidden state and degenerates to independent marginal sampling;
5. Checkpoint metadata ``params_sha256``/``model_id`` compatibility;
6. Frozen seed namespaces, DDA-H NPZ identity, and QAC/Copula frozen asset entry points.
"""
from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from gpu_forecasting.calibration import (
    CalibrationError,
    apply_frozen_map,
    load_frozen_qac_maps,
)
from gpu_forecasting.config import DEFAULTS
from gpu_forecasting.copula import (
    CopulaError,
    load_frozen_residual_intervals,
    tie_intervals,
)
from gpu_forecasting.crbm import CRBM, initialise_crbm
from gpu_forecasting.encoding import (
    DDAHCodec,
    EncodingError,
    physical_to_gray_table,
)
from gpu_forecasting.forecasting import (
    PredictionConfig,
    predict_origin_sa,
)
from gpu_forecasting.samplers.exact import (
    exact_iid_joint_codes,
    exact_joint_marginal_check,
)
from gpu_forecasting.samplers.kaiwu_sa import (
    KaiwuSAAdapter,
    SAConfig,
    SAError,
)
from gpu_forecasting.seeds import (
    SA_TRAINING_SEED_NAMESPACE,
    gibbs_seed,
    sa_training_seed,
    sdk_seed,
)
from gpu_forecasting.training import (
    TrainingConfig,
    TrainingError,
    negative_stats_from_samples,
    train,
)

DV, DH = 28, 8


class _RecordingMockSA:
    """Offline mock SA: records seed and call count, returns 32×37 ±1 spins."""

    def __init__(self):
        self.seeds = []
        self.calls = 0

    def __call__(self, J, *, seed, call_index):
        rng = np.random.default_rng(int(seed) + 1009 * int(call_index))
        spins = rng.choice([-1.0, 1.0], size=(32, 37))
        spins[:, -1] = 1.0
        self.seeds.append(int(seed))
        self.calls += 1
        return spins


def _toy_model(condition_dim: int, seed: int = 11, scale: float = 0.05) -> CRBM:
    return initialise_crbm(condition_dim, seed=seed, scale=scale)


class VisibleRBRegressionTest(unittest.TestCase):
    def test_condition_broadcasting_matches_manual_formula(self):
        model = _toy_model(5)
        rng = np.random.default_rng(4)
        n_cond, n_sample = 3, 4
        s = (rng.random((n_cond, n_sample, DV)) < 0.5).astype(np.float64)
        c = rng.normal(size=(n_cond, 5))
        got = negative_stats_from_samples(model, s, c)

        # Compute manually per condition and per sample; never reuse the implementation under test.
        r = np.empty((n_cond, n_sample, DH))
        for b in range(n_cond):
            for k in range(n_sample):
                field = model.hidden_bias + c[b] @ model.hidden_condition_coef.T
                r[b, k] = 1.0 / (1.0 + np.exp(
                    -((s[b, k] @ model.quadratic_coef) + field)
                ))
        expected = {
            "mu_v": s.mean(axis=1).mean(axis=0),
            "mu_h": r.mean(axis=1).mean(axis=0),
            "M_vh": np.einsum("bsi,bsj->bij", s, r).mean(axis=0) / n_sample,
            "U_stat": s.mean(axis=1).T @ c / n_cond,
            "V_stat": r.mean(axis=1).T @ c / n_cond,
        }
        for key in expected:
            np.testing.assert_allclose(got[key], expected[key], rtol=0.0, atol=1e-12)

    def test_batch_equals_sample_count_does_not_hide_broadcast(self):
        model = _toy_model(4)
        rng = np.random.default_rng(5)
        n = 3
        s = (rng.random((n, n, DV)) < 0.5).astype(np.float64)
        c = rng.normal(size=(n, 4))
        got = negative_stats_from_samples(model, s, c)
        self.assertEqual(got["M_vh"].shape, (DV, DH))
        self.assertTrue(np.all(np.isfinite(got["M_vh"])))


class SAConfigAndInferenceRegressionTest(unittest.TestCase):
    def test_from_mapping_returns_object_and_separates_budgets(self):
        base = {
            "samples_per_call": 32,
            "calls_per_origin": 64,
            "training_samples_per_condition": 32,
            "n_spins": 37,
            "unknown_future_key": "ignored",
        }
        infer = SAConfig.from_mapping(base, purpose="inference")
        self.assertIsInstance(infer, SAConfig)
        infer.validate()

        training = SAConfig.from_mapping(base, purpose="training")
        training.validate()
        self.assertEqual(training.samples_per_condition, 32)
        self.assertEqual(training.calls_per_condition, 1)

        # Inference budget must not be applied to training; training budget must not be applied to inference.
        import dataclasses

        with self.assertRaises(SAError):
            dataclasses.replace(training, samples_per_condition=64).validate()
        with self.assertRaises(SAError):
            SAConfig.from_mapping(
                {**base, "calls_per_origin": 1}, purpose="inference"
            ).validate()

    def test_sa_inference_splits_visible_and_joint_bits(self):
        model = _toy_model(4)
        c = np.random.default_rng(6).normal(size=(1, 4))
        infer = SAConfig.from_mapping(
            {"samples_per_call": 32, "calls_per_origin": 64}, purpose="inference"
        )
        mock = _RecordingMockSA()
        adapter = KaiwuSAAdapter(mock, config=infer)
        out = adapter.sample_condition(
            model, c, seed=7, gpu="A10-P01", training_seed=42,
            inference_seed=42, origin=3549,
        )
        self.assertEqual(out["visible_bits"].shape, (2048, DV))
        self.assertEqual(out["bits"].shape, (2048, DV))
        self.assertEqual(out["joint_bits"].shape, (2048, DV + DH))
        self.assertEqual(out["hidden_bits"].shape, (2048, DH))
        np.testing.assert_array_equal(
            out["visible_bits"], out["joint_bits"][:, :DV]
        )
        self.assertEqual(out["meta"]["n_visible"], 28)
        self.assertEqual(out["meta"]["n_joint"], 36)
        self.assertEqual(out["meta"]["seed_basis"], "C5DD_FROZEN_SDK_SEED")
        expected = [sdk_seed("A10-P01", 42, 42, 3549, k) for k in range(64)]
        self.assertEqual(mock.seeds, expected)

    def test_predict_origin_sa_accepts_2048_joint_samples(self):
        model = _toy_model(4)
        c = np.random.default_rng(7).normal(size=(1, 4))
        codec = DDAHCodec.from_centres(
            np.tile(np.arange(-64, 64, dtype=np.int64), (4, 1))
        )
        mock = _RecordingMockSA()
        cfg = PredictionConfig(
            backend="sa",
            n_samples=2048,
            seed=42,
            sa=SAConfig(),
        )
        out = predict_origin_sa(
            model, c, codec=codec, anchor=100.0, solver=KaiwuSAAdapter(mock),
            config=cfg, gpu="A10-P01", training_seed=42, origin=3549,
        )
        self.assertEqual(out["values"].shape, (2048, 4))
        self.assertEqual(out["meta"]["backend"], "sa")
        self.assertTrue(np.all(out["values"] >= 0.0))


class ExactIIDRegressionTest(unittest.TestCase):
    def test_exact_iid_preserves_shared_hidden_state(self):
        model = _toy_model(4, seed=13, scale=1.0)
        c = np.random.default_rng(8).normal(size=(1, 4))
        checks = exact_joint_marginal_check(model, c)
        self.assertLess(checks["max_abs_joint_marginal_minus_direct"], 1e-12)
        self.assertLess(checks["hidden_weight_sum_error"], 1e-15)
        self.assertLess(checks["q_normalization_error"], 1e-12)

        w, q = model.exact_joint_gray(c)
        w, q = w[0], q[0]  # q: [4,128,256]
        q_phys = np.take(q, physical_to_gray_table(), axis=1)
        # Event "H1 and H2 both fall in physical state 86": under a shared hidden state,
        # the joint probability is significantly different from the product of the two
        # marginals (this state has moderate probability and allows empirical-frequency checking).
        g = 86
        joint_event = float(np.sum(w * q_phys[0, g, :] * q_phys[1, g, :]))
        independent = float((w @ q_phys[0, g, :]) * (w @ q_phys[1, g, :]))
        self.assertGreater(abs(joint_event - independent), 0.2 * joint_event)
        self.assertGreater(joint_event, 1e-3)

        codes, meta = exact_iid_joint_codes(model, c, n_samples=40000,
                                            rng=np.random.default_rng(9))
        empirical = float(np.mean((codes[:, 0] == g) & (codes[:, 1] == g)))
        self.assertLess(abs(empirical - joint_event), 3e-3)
        self.assertEqual(meta["joint_semantics"],
                         "p(v1..v4|c)=sum_z p(z|c)prod_h p(v_h|z,c)")

    def test_exact_iid_rng_order_matches_frozen_rule(self):
        model = _toy_model(3, seed=17, scale=1.0)
        c = np.random.default_rng(10).normal(size=(1, 3))
        w, q = model.exact_joint_gray(c)
        w, q = w[0], q[0]
        q_phys = np.take(q, physical_to_gray_table(), axis=1)
        # Matches frozen joint.mixture: q layout is [256,4,128].
        q_frozen = np.transpose(q_phys, (2, 0, 1))
        n = 512
        codes, _ = exact_iid_joint_codes(model, c, n_samples=n,
                                         rng=np.random.default_rng(12345))

        rng = np.random.default_rng(12345)
        z = rng.choice(w.size, size=n, p=w)
        u = rng.random((n, q_frozen.shape[1]))
        cdf = np.cumsum(q_frozen[z], axis=-1)
        cdf[..., -1] = 1.0
        expected = np.sum(cdf <= u[..., None], axis=-1)
        np.testing.assert_array_equal(codes, expected)


class SeedNamespaceRegressionTest(unittest.TestCase):
    def test_training_seed_uses_frozen_namespace(self):
        gpu, strategy, tseed, step, i = "A10-P01", "SA256_N32_VISIBLE_RB", 42, 3, 7
        text = "|".join((SA_TRAINING_SEED_NAMESPACE, gpu, strategy,
                         str(tseed), str(step), str(i), "SA256_N32"))
        expected = int(hashlib.sha256(text.encode()).hexdigest()[:16], 16) & 0xFFFFFFFF
        self.assertEqual(sa_training_seed(gpu, strategy, tseed, step, i), expected)

    def test_prediction_seed_namespaces(self):
        self.assertEqual(gibbs_seed("A10-P01", 42, 42, 3549),
                         int.from_bytes(hashlib.sha256(
                             b"C5DD|GIBBS|A10-P01|T42|I42|O3549|CHAIN_BLOCK"
                         ).digest()[:4], "big") % (2**31 - 1))
        self.assertEqual(sdk_seed("A10-P01", 42, 42, 3549, 0),
                         int.from_bytes(hashlib.sha256(
                             b"C5DD|SDK|SA|A10-P01|T42|I42|O3549|C0"
                         ).digest()[:4], "big") % (2**31 - 1))


class TrainingSAWithMockRegressionTest(unittest.TestCase):
    def test_sa_training_uses_one_call_per_condition_and_frozen_seeds(self):
        model = _toy_model(4)
        rng = np.random.default_rng(12)
        bits = (rng.random((2, DV)) < 0.5).astype(np.float64)
        conds = rng.normal(size=(2, 4))
        cfg = TrainingConfig(
            backend="sa", epochs=1, batch_size=2, seed=42,
            gpu="A10-P01", sa_strategy="SA256_N32_VISIBLE_RB",
            sa_samples_per_condition=32, sa_calls_per_condition=1,
        )
        mock = _RecordingMockSA()
        adapter = KaiwuSAAdapter(mock, config=SAConfig.from_mapping(
            {"samples_per_call": 32, "calls_per_origin": 64}, purpose="training"
        ))
        _, history = train(model, bits, conds, config=cfg, sa_solver=adapter)
        expected = [sa_training_seed("A10-P01", "SA256_N32_VISIBLE_RB", 42, 1, i)
                    for i in range(2)]
        self.assertEqual(mock.seeds, expected)
        self.assertEqual(mock.calls, 2)  # 1 call per condition, not 64
        self.assertEqual(history["sa_calls"], 2)
        self.assertEqual(history["orders_source"], "LOCAL_RNG")

    def test_sa_training_rejects_modified_budget(self):
        cfg = TrainingConfig(backend="sa", sa_samples_per_condition=64)
        with self.assertRaises(TrainingError):
            cfg.validate()
        cfg = TrainingConfig(backend="sa", sa_calls_per_condition=64)
        with self.assertRaises(TrainingError):
            cfg.validate()


class FrozenAssetEntryRegressionTest(unittest.TestCase):
    def test_config_six_gpu_geometry(self):
        geometry = {
            "A10-P01": (24, 443), "A100-P00": (12, 227),
            "A800-P00": (12, 227), "GPU1-P00": (12, 227),
            "GPU2-P01": (24, 443), "H800-P00": (12, 227),
        }
        for gpu, (w, d) in geometry.items():
            self.assertEqual(DEFAULTS["data"]["window"][gpu], w)
            self.assertEqual(DEFAULTS["data"]["condition_dim"][gpu], d)

    def test_codec_npz_authoritative_load_and_identity(self):
        centres = np.tile(np.arange(-64, 64, dtype=np.int64), (4, 1))
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "codec.npz"
            np.savez(path, centres=centres)
            codec = DDAHCodec.load_npz(path)
            np.testing.assert_array_equal(codec.centres, centres)
            sha = codec.identity()["centres_sha256"]
            DDAHCodec.load_npz(path, expected_centres_sha256=sha)
            with self.assertRaises(EncodingError):
                DDAHCodec.load_npz(path, expected_centres_sha256="0" * 64)

    def test_qac_frozen_map_load_apply_and_sha(self):
        values = [0.0, 0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 1.0]
        nodes = list(values)

        def record(backend):
            return {
                "algorithm_id": "QAC_V1", "backend": backend, "gpu": "A10-P01",
                "nodes": nodes, "values": values, "n_nodes": 11,
                "endpoints_pinned": True, "monotone": True,
            }

        payload = {"algorithm": "QAC_V1",
                   "maps": {"B": {"A10-P01": record("B")},
                            "F": {"A10-P01": record("F")}}}
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "qac.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            loaded = load_frozen_qac_maps(path, expected_sha256=sha)
            atoms = np.arange(8, dtype=np.float64)
            pmf = np.ones(8) / 8.0
            a, q, diag = apply_frozen_map(
                loaded, backend="B", gpu="A10-P01", pmf=pmf, atoms=atoms
            )
            np.testing.assert_array_equal(a, atoms)
            self.assertAlmostEqual(float(q.sum()), 1.0, places=12)
            self.assertEqual(diag["qac_map_backend"], "B")
            with self.assertRaises(CalibrationError):
                load_frozen_qac_maps(path, expected_sha256="0" * 64)

    def test_copula_residual_library_npz(self):
        rng = np.random.default_rng(13)
        residuals = rng.normal(size=(64, 4))
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "fit_residuals.npz"
            np.savez(path, **{f"residual_h{h}": residuals[:, h - 1]
                              for h in range(1, 5)})
            frozen = load_frozen_residual_intervals(path)
            lo, hi = tie_intervals(residuals)
            np.testing.assert_array_equal(frozen.lo, lo)
            np.testing.assert_array_equal(frozen.hi, hi)
            with self.assertRaises(CopulaError):
                load_frozen_residual_intervals(path, expected_sha256="0" * 64)


class FrozenCheckpointMetadataRegressionTest(unittest.TestCase):
    def test_params_sha256_and_model_id_keys(self):
        try:
            import torch
        except Exception:
            self.skipTest("torch unavailable")
        from gpu_forecasting.crbm import frozen_param_sha256_f32

        rng = np.random.default_rng(14)
        state = {
            "quadratic_coef": torch.tensor(rng.normal(size=(DV, DH)), dtype=torch.float32),
            "linear_bias": torch.tensor(rng.normal(size=(DV + DH,)), dtype=torch.float32),
            "visible_condition_coef": torch.tensor(rng.normal(size=(DV, 3)), dtype=torch.float32),
            "hidden_condition_coef": torch.tensor(rng.normal(size=(DH, 3)), dtype=torch.float32),
        }
        sha = frozen_param_sha256_f32(state, torch=torch)
        for hash_key in ("params_sha256", "param_sha256"):
            payload = {
                "model_state": state,
                "model_id": "A10-P01",
                "seed": 42,
                "global_step": 950,
                hash_key: sha,
            }
            with tempfile.TemporaryDirectory() as td:
                path = Path(td) / "FINAL.pt"
                torch.save(payload, str(path))
                model = CRBM.load(path)
                self.assertEqual(model.metadata["gpu"], "A10-P01")
                self.assertEqual(model.metadata["seed"], 42)
                self.assertEqual(model.metadata["step"], 950)
                self.assertEqual(model.metadata["checkpoint_param_sha256"], sha)
                self.assertEqual(model.metadata["frozen_float32_param_sha256"], sha)
                self.assertEqual(model.num_visible, DV)
                self.assertEqual(model.num_hidden, DH)
                self.assertEqual(model.condition_dim, 3)


if __name__ == "__main__":
    unittest.main()
