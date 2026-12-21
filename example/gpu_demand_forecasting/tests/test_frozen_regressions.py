"""Source-anchored regression tests for frozen research source/assets (automatically skipped when assets are missing).

These tests bind the customer implementation directly to the frozen research implementation:

* Frozen M2A float32 Gibbs sequences match sample by sample;
* Exact-IID joint sampling matches frozen ``joint.sample_mix`` sample by sample;
* The distributed DDA-H codec matches the authoritative NPZ identity;
* Frozen QAC maps match the distributed assets;
* Rescoring with frozen raw predictions reproduces the per-origin metrics field by field.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import unittest
from pathlib import Path

import numpy as np

from gpu_forecasting.calibration import load_frozen_qac_maps
from gpu_forecasting.crbm import CRBM
from gpu_forecasting.encoding import DDAHCodec, physical_to_gray_table
from gpu_forecasting.metrics import empirical_pmf, pmf_metrics
from gpu_forecasting.samplers.exact import exact_iid_joint_samples
from gpu_forecasting.samplers.gibbs import (
    GibbsInferenceConfig,
    run_frozen_torch_inference,
)
from gpu_forecasting.seeds import gibbs_seed

ROOT = Path(__file__).resolve().parents[1]
RESEARCH = Path(os.environ.get(
    "GPU_FORECASTING_RESEARCH_ROOT",
    "<RESEARCH_PHASE2>",
))
PHASE2 = RESEARCH / "phase2"
A3 = PHASE2 / "p2_final_a3_gibbs_sa_fair_comparison_and_qac_v1_0"
C5DD = PHASE2 / "c5_d_d"
C4 = PHASE2 / "p2_c4_independent_test_v1_0"
C5DB = PHASE2 / "c5_d_b"
E10_A10 = (PHASE2 / "phase2_final_convergence_handoff_v2_0/assets/"
           "unified_core_v2_0/b7_members/runs/"
           "A10_DDA_H_GRAY_W24_FULL_TRAIN_S42/checkpoints/E10.pt")
DERIVED = (PHASE2 / "p2_s0_r1_research_ready_baseline_v1_0/assets/"
           "p0_review_extracted/"
           "P2_CLIENT_P0_REAL_DATA_AND_SIX_CURVES_FASTTRACK_20261124/"
           "artifacts/derived")


def _via_import(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@unittest.skipUnless(
    E10_A10.is_file() and (C5DD / "results").is_dir(), "frozen research assets unavailable"
)
class FrozenA10GibbsRegressionTest(unittest.TestCase):
    def test_origin_3549_bitwise_frozen_reproduction(self):
        condition = np.load(DERIVED / "A10-P01" / "dev_conds.npy")[458]
        frozen = np.load(
            C5DD / "results/sampling/B/I42/T42/A10/"
            "PRIMARY_RESERVED_200/origin_3549.npz"
        )
        model = CRBM.load(E10_A10)
        codec = DDAHCodec.load(ROOT / "assets/codecs/A10/DDA_H_V1.npz")
        self.assertEqual(model.condition_dim, 443)
        self.assertEqual(model.num_visible, 28)
        seed = gibbs_seed("A10-P01", 42, 42, 3549)
        out = run_frozen_torch_inference(
            model, condition, codec=codec, anchor=float(frozen["anchor"]),
            config=GibbsInferenceConfig(), seed=seed,
        )
        np.testing.assert_array_equal(
            out["bits"].astype(np.uint8), frozen["bits"]
        )
        self.assertTrue(np.array_equal(out["values"], frozen["values"]))
        self.assertEqual(
            hashlib.sha256(out["bits"].astype(np.uint8).tobytes()).hexdigest()[:16],
            "13a6cd88b2c3bb9b",
        )
        self.assertEqual(
            out["values"].shape, (2048, 4)
        )


@unittest.skipUnless(
    E10_A10.is_file() and (A3 / "work/review_staging/predictions").is_dir(),
    "frozen research assets unavailable",
)
class FrozenExactIIDRegressionTest(unittest.TestCase):
    def test_matches_frozen_joint_sample_mix(self):
        joint_py = (PHASE2 / "p2_c5_b_joint_distribution_benchmark_v1_0/"
                   "authority/C5A/code/joint.py")
        if not joint_py.is_file():
            self.skipTest("frozen joint.py unavailable")
        frozen = np.load(
            A3 / "results/sampling/B/T42/A10/FULL_VALIDATION_658/origin_3091.npz"
        )
        condition = np.load(DERIVED / "A10-P01" / "dev_conds.npy")[0]
        anchor = float(frozen["anchor"])
        model = CRBM.load(E10_A10)
        codec = DDAHCodec.load(ROOT / "assets/codecs/A10/DDA_H_V1.npz")
        w, q = model.exact_joint_gray(condition)
        w, q = w[0], q[0]
        q_phys = np.take(q, physical_to_gray_table(), axis=1)  # [4,128,256]
        q_frozen = np.transpose(q_phys, (2, 0, 1))             # [256,4,128]
        atoms = np.maximum(
            0.0, anchor + codec.centres.astype(np.float64)
        )  # [4,128]
        joint = _via_import(joint_py, "frozen_joint_c5a")
        rng = np.random.default_rng(20261211)
        expected = joint.sample_mix(w, q_frozen, atoms, 512, rng)

        values, codes, meta = exact_iid_joint_samples(
            model, condition, codec=codec, anchor=anchor, n_samples=512,
            rng=np.random.default_rng(20261211),
        )
        np.testing.assert_array_equal(values, expected)
        self.assertEqual(meta["joint_semantics"],
                         "p(v1..v4|c)=sum_z p(z|c)prod_h p(v_h|z,c)")


@unittest.skipUnless(
    (ROOT / "assets/registry.json").is_file()
    and (ROOT / "assets/codecs/A10/DDA_H_V1.npz").is_file()
    and (ROOT / "results/frozen/EXP-06/A3_QAC_FITTED_MAPS.json").is_file(),
    "delivered customer assets unavailable",
)
class DeliveredAssetIdentityRegressionTest(unittest.TestCase):
    def test_six_codecs_json_and_npz_identity(self):
        registry = json.loads((ROOT / "assets/registry.json").read_text(encoding="utf-8"))
        delivered = [e for e in registry["delivered_assets"]
                     if e.get("asset_type") == "DDA_H_CODEC"]
        self.assertEqual(len(delivered), 6)
        for entry in delivered:
            npz_path = ROOT / entry["customer_path"]
            json_path = ROOT / entry["convenience_json_path"]
            self.assertEqual(
                hashlib.sha256(npz_path.read_bytes()).hexdigest(),
                entry["sha256"],
            )
            self.assertEqual(
                hashlib.sha256(json_path.read_bytes()).hexdigest(),
                entry["json_sha256"],
            )
            with np.load(npz_path, allow_pickle=False) as z:
                centres = np.asarray(z["centres"], dtype=np.int64)
            view = json.loads(json_path.read_text(encoding="utf-8"))
            np.testing.assert_array_equal(np.asarray(view["centres"]), centres)
            self.assertEqual(
                view["centres_sha256"],
                DDAHCodec.load_npz(npz_path).identity()["centres_sha256"],
            )

    def test_delivered_qac_maps(self):
        path = ROOT / "results/frozen/EXP-06/A3_QAC_FITTED_MAPS.json"
        expected_sha = ("556a4295665c2cada34744c2094f39a2e536e6c8efbc2075"
                        "d9a7b6baab20775a")
        loaded = load_frozen_qac_maps(path, expected_sha256=expected_sha)
        self.assertEqual(set(loaded["maps"]), {"B", "F"})
        self.assertEqual(set(loaded["maps"]["B"]),
                         {"A10-P01", "A100-P00", "A800-P00",
                          "GPU1-P00", "GPU2-P01", "H800-P00"})
        from gpu_forecasting.calibration import qac_map_values

        for backend in ("B", "F"):
            for gpu, entry in loaded["maps"][backend].items():
                self.assertEqual(entry["backend"], backend)
                self.assertEqual(entry["gpu"], gpu)
                v = qac_map_values(entry)
                self.assertEqual(v.shape, (11,))
                self.assertEqual(v[0], 0.0)
                self.assertEqual(v[-1], 1.0)
                self.assertTrue(np.all(np.diff(v) >= 0.0))


@unittest.skipUnless(
    (A3 / "results/sampling/B/T42/A10").is_dir()
    and (C5DD / "results/sampling/B/I42/T42/A10").is_dir()
    and (DERIVED / "A10-P01/dev_y_gcu.npy").is_file()
    and (ROOT / "results/frozen/EXP-05/A3_PER_ORIGIN_METRICS.npz").is_file(),
    "frozen raw predictions, labels or per-origin scores unavailable",
)
class FrozenRescoringRegressionTest(unittest.TestCase):
    """Recompute PMF/scores from frozen raw predictions, reproducing per-origin metrics field by field."""

    MODEL = "B_GIBBS_TRAINED_GIBBS"

    @classmethod
    def setUpClass(cls):
        cls.per_origin = np.load(
            ROOT / "results/frozen/EXP-05/A3_PER_ORIGIN_METRICS.npz"
        )
        cls.y = np.load(DERIVED / "A10-P01" / "dev_y_gcu.npy")

    def _prediction(self, origin: int) -> np.ndarray:
        if origin >= 3549:
            path = (C5DD / "results/sampling/B/I42/T42/A10/"
                    f"PRIMARY_RESERVED_200/origin_{origin}.npz")
        else:
            path = (A3 / "results/sampling/B/T42/A10/"
                    f"FULL_VALIDATION_658/origin_{origin}.npz")
        with np.load(path, allow_pickle=False) as z:
            codes = np.asarray(z["codes"], dtype=np.int64)
            centres = np.asarray(z["codec_centres_DDA_H"], dtype=np.int64)
        history_path = (C4 / "work" / "custody" / "conditions" / "A10-P01.npz")
        if not history_path.is_file():
            raise unittest.SkipTest("raw history anchor asset unavailable")
        with np.load(history_path, allow_pickle=False) as z:
            raw_history = np.asarray(z["history_y"], dtype=np.float64)
        anchor = float(raw_history[int(origin)])
        atoms = np.maximum(0.0, anchor + centres.astype(np.float64))
        return atoms[np.arange(4)[None, :], codes]

    def test_two_frozen_origins_match_all_marginal_scores(self):
        for origin in (3091, 3549):
            idx = origin - 3091
            values = self._prediction(origin)
            self.assertEqual(values.shape, (2048, 4))
            crps, mae, sse = [], [], []
            for h in range(4):
                atoms, pmf = empirical_pmf(values[:, h])
                metric = pmf_metrics(pmf, atoms, self.y[idx, h])
                crps.append(metric["crps"])
                mae.append(metric["mae"])
                sse.append(metric["sse"])
            key = f"FULL_VALIDATION_658|A10-P01|{self.MODEL}|B|"
            np.testing.assert_allclose(
                np.asarray(crps), self.per_origin[key + "crps_h"][idx],
                rtol=0.0, atol=1e-11,
            )
            self.assertAlmostEqual(
                float(np.sum(mae)),
                float(self.per_origin[key + "mae_sum"][idx]),
                places=10,
            )
            self.assertAlmostEqual(
                float(np.sum(sse)),
                float(self.per_origin[key + "sse_sum"][idx]),
                places=8,
            )
            self.assertAlmostEqual(
                float(np.sum(np.abs(self.y[idx]))),
                float(self.per_origin[key + "abs_y_sum"][idx]),
                places=8,
            )


if __name__ == "__main__":
    unittest.main()
