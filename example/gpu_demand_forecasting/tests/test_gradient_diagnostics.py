"""Equal-sample Gibbs/SA gradient diagnostic tests (offline, synthetic)."""
from __future__ import annotations

import unittest

import numpy as np

from gpu_forecasting import gradient_diagnostics as G

try:
    import torch
    TORCH_PRESENT = True
except Exception:  # noqa: BLE001
    torch = None
    TORCH_PRESENT = False

DV, DH = 28, 8


def _flat_theta(dc: int, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.concatenate([
        rng.normal(0.0, 0.05, DV * DH),
        rng.normal(0.0, 0.05, DV + DH),
        rng.normal(0.0, 0.05, (DV + DH) * dc),
    ])


@unittest.skipUnless(TORCH_PRESENT, "torch unavailable")
class GradientDiagnosticTest(unittest.TestCase):
    def test_unpack_theta_shape_and_validation(self):
        theta = _flat_theta(5)
        W, a, b, U, V = G.unpack_theta(theta)
        self.assertEqual(tuple(W.shape), (DV, DH))
        self.assertEqual(tuple(a.shape), (DV,))
        self.assertEqual(tuple(b.shape), (DH,))
        self.assertEqual(tuple(U.shape), (DV, 5))
        self.assertEqual(tuple(V.shape), (DH, 5))
        with self.assertRaises(G.GradientDiagnosticError):
            G.unpack_theta(np.zeros(100))

    def test_gibbs_samples_determinism_shapes_and_modes(self):
        theta = _flat_theta(4)
        W, a, b, U, V = G.unpack_theta(theta)
        rng = np.random.default_rng(2)
        c = torch.tensor(rng.normal(size=(3, 4)), dtype=torch.float32)
        v = torch.tensor((rng.random((3, DV)) < 0.5).astype(np.float32))
        v1, h1 = G.gibbs_samples(W, a, b, U, V, c, v, K=5, S=8, seed=11)
        v2, h2 = G.gibbs_samples(W, a, b, U, V, c, v, K=5, S=8, seed=11)
        v3, _ = G.gibbs_samples(W, a, b, U, V, c, v, K=5, S=8, seed=12)
        self.assertEqual(tuple(v1.shape), (3, 8, DV))
        self.assertEqual(tuple(h1.shape), (3, 8, DH))
        self.assertTrue(torch.equal(v1, v2))
        self.assertTrue(torch.equal(h1, h2))
        self.assertFalse(torch.equal(v1, v3))
        self.assertTrue(torch.all((v1 == 0) | (v1 == 1)))
        vs, hs = G.gibbs_samples(W, a, b, U, V, c, v, K=5, S=8, seed=11,
                                 mode="sequential_chain")
        self.assertEqual(tuple(vs.shape), (3, 8, DV))
        self.assertEqual(tuple(hs.shape), (3, 8, DH))
        with self.assertRaises(G.GradientDiagnosticError):
            G.gibbs_samples(W, a, b, U, V, c, v, mode="unknown")

    def test_visible_rb_statistics_match_manual_formula(self):
        theta = _flat_theta(4)
        W, a, b, U, V = G.unpack_theta(theta)
        rng = np.random.default_rng(3)
        c = torch.tensor(rng.normal(size=(2, 4)), dtype=torch.float32)
        samples = torch.tensor((rng.random((2, 3, DV)) < 0.5).astype(np.float32))
        hidden = torch.tensor((rng.random((2, 3, DH)) < 0.5).astype(np.float32))
        got = G.stats_from_samples(W, a, b, U, V, c, samples, use_rb=True)
        manual_r = []
        for b_idx in range(2):
            field = b + c[b_idx] @ V.t()
            manual_r.append(torch.sigmoid(samples[b_idx] @ W + field))
        manual_r = torch.stack(manual_r, dim=0)
        self.assertTrue(torch.allclose(
            got["M_vh"].float(),
            (torch.einsum("bsi,bsj->bij", samples, manual_r) / samples.shape[1]).mean(0).float(),
            atol=1e-5,
        ))
        raw = G.stats_from_samples(W, a, b, U, V, c, samples, hidden=hidden, use_rb=False)
        self.assertEqual(tuple(raw["M_vh"].shape), (DV, DH))
        with self.assertRaises(G.GradientDiagnosticError):
            G.stats_from_samples(W, a, b, U, V, c, samples, use_rb=False)

    def test_gradient_metrics_zero_reference_and_snapshot_variants(self):
        theta = _flat_theta(4)
        grad_zero = {name: np.zeros(1) for name in G.PARAMS}
        grad_one = {name: np.ones(4) for name in G.PARAMS}
        zero_metrics = G.grad_metrics(grad_zero, grad_zero)
        self.assertIsNone(zero_metrics["relative_rmse"])
        self.assertIsNone(zero_metrics["cosine"])
        one_metrics = G.grad_metrics(grad_one, grad_one)
        self.assertEqual(one_metrics["relative_rmse"], 0.0)
        self.assertAlmostEqual(one_metrics["cosine"], 1.0 / 1.0, places=12)

        rng = np.random.default_rng(4)
        conditions = rng.normal(size=(12, 4))
        snapshot = {
            "theta_before": theta,
            "indices": np.arange(3, dtype=np.int64),
            "v_data": (rng.random((3, DV)) < 0.5).astype(np.float32),
            "step": 7,
            "pos_v_mean": rng.normal(size=DV),
            "pos_r_mean": rng.normal(size=DH),
            "pos_M_vh": rng.normal(size=(DV, DH)),
            "pos_U_stat": rng.normal(size=(DV, 4)),
            "pos_V_stat": rng.normal(size=(DH, 4)),
            "neg_exact_mu_v": rng.normal(size=DV),
            "neg_exact_mu_h": rng.normal(size=DH),
            "neg_exact_M_vh": rng.normal(size=(DV, DH)),
            "neg_exact_U_stat": rng.normal(size=(DV, 4)),
            "neg_exact_V_stat": rng.normal(size=(DH, 4)),
        }
        grad_shapes = {
            "quadratic_coef": (DV, DH),
            "linear_bias": (DV + DH,),
            "visible_condition_coef": (DV, 4),
            "hidden_condition_coef": (DH, 4),
        }
        for name in G.PARAMS:
            snapshot["grad_exact_" + name] = rng.normal(size=grad_shapes[name])
        # Stored strategy statistics create the historical A/D reference rows.
        for k in ("mu_v", "mu_h", "M_vh", "U_stat", "V_stat"):
            snapshot["neg_strategy_" + k] = snapshot["neg_exact_" + k]
        for name in G.PARAMS:
            snapshot["grad_strategy_" + name] = snapshot["grad_exact_" + name]
        out = G.run_snapshot_variants(
            snapshot, conditions, strategy="GIBBS_CD5",
            metadata_key="synthetic|S42|A10|step7|abc", K=5, S=8,
        )
        variants = [row["variant"] for row in out["variants"]]
        self.assertEqual(variants, [
            "A_GIBBS_CD5_1_SAMPLE_VISIBLE_RB",
            "B_GIBBS_CD5_32_SAMPLE_VISIBLE_RB",
            "C_GIBBS_CD5_32_SAMPLE_RAW_JOINT",
            "BSEQ_GIBBS_CD5_32_SAMPLE_SEQUENTIAL_RB",
        ])
        for row in out["variants"]:
            self.assertTrue(np.isfinite(row["relative_rmse"]))
            self.assertTrue(np.isfinite(row["cosine"]))
        self.assertEqual(len(out["stats_rows"]), 4 * len(G.BLOCKS))
        out2 = G.run_snapshot_variants(
            snapshot, conditions, strategy="GIBBS_CD5",
            metadata_key="synthetic|S42|A10|step7|abc", K=5, S=8,
        )
        self.assertEqual(
            [r["relative_rmse"] for r in out["variants"]],
            [r["relative_rmse"] for r in out2["variants"]],
        )


if __name__ == "__main__":
    unittest.main()
