"""Offline unit and integration tests for the BiVAE-CPI QBM-VAE reproduction."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

import kaiwu as kw


EXAMPLE_DIR = Path(__file__).resolve().parents[1] / "example" / "bivae_cpi"


def _load_example_module(module_name: str):
    """Import a sibling module from example/bivae_cpi cleanly."""
    example_str = str(EXAMPLE_DIR)
    if example_str not in sys.path:
        sys.path.insert(0, example_str)
    full_name = f"bivae_cpi_{module_name}"
    spec = importlib.util.spec_from_file_location(
        full_name, EXAMPLE_DIR / f"{module_name}.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[full_name] = module
    spec.loader.exec_module(module)
    return module


class TestBiVAECPIModules(unittest.TestCase):
    """Verify samplers, KPP Boltzmann priors, pure-PyTorch GIN/CNN, splits, and CLI."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.samplers = _load_example_module("samplers")
        cls.models = _load_example_module("models")
        cls.data = _load_example_module("data")
        cls.benchmark = _load_example_module("train_benchmark")

    def test_local_boltzmann_sampler_minimizes_small_ising_hamiltonian(self):
        """LocalBoltzmannSampler must obey H = -s^T J s and return valid +-1 spins."""
        # Strong ferromagnetic couplings favor all-aligned spins with aux=+1.
        j_mat = np.array(
            [
                [0.0, 2.0, 0.0, 1.5],
                [2.0, 0.0, 2.0, 1.5],
                [0.0, 2.0, 0.0, 1.5],
                [1.5, 1.5, 1.5, 0.0],
            ],
            dtype=np.float64,
        )
        sampler = self.samplers.LocalBoltzmannSampler(
            num_reads=16, num_sweeps=25, beta_start=0.5, beta_end=4.0, seed=0
        )
        spins = sampler.solve(j_mat)
        self.assertEqual(spins.shape, (16, 4))
        self.assertTrue(np.all((spins == -1.0) | (spins == 1.0)))
        decoded = (spins[:, :-1] * spins[:, -1:] + 1.0) / 2.0
        # Ground state has all binary variables equal to 1.
        self.assertGreaterEqual(float(decoded.mean()), 0.95)

    def test_create_sampler_cim_sets_checkpoint_dir_before_construction(self):
        """CIM backend must configure CheckpointManager.save_dir prior to CIMOptimizer."""
        recorded = {}
        previous_save_dir = kw.common.CheckpointManager.save_dir

        class DummyCIM:
            def __init__(self, **kwargs):
                recorded["save_dir"] = kw.common.CheckpointManager.save_dir
                recorded["kwargs"] = kwargs

            def solve(self, ising_matrix):
                return np.ones((1, ising_matrix.shape[0]), dtype=np.float64)

        def fake_reducer(opt, precision=8):
            recorded["precision"] = precision
            return opt

        try:
            with tempfile.TemporaryDirectory() as tmp:
                with mock.patch.object(kw.cim, "CIMOptimizer", DummyCIM), mock.patch(
                    "kaiwu.torch_plugin._kaiwu_compat.PrecisionReducer", fake_reducer
                ):
                    sampler = self.samplers.create_sampler(
                        "cim",
                        num_reads=4,
                        task_name="unit_test_cim",
                        save_dir=tmp,
                        precision=8,
                    )
                    self.assertIsInstance(sampler, DummyCIM)
                    self.assertEqual(Path(recorded["save_dir"]), Path(tmp).resolve())
                    self.assertEqual(recorded["kwargs"]["task_name"], "unit_test_cim")
                    self.assertEqual(recorded["precision"], 8)
        finally:
            kw.common.CheckpointManager.save_dir = previous_save_dir

    def test_qbm_vae_alternating_gradients_and_coupling_ablation(self):
        """Coupled BiQBMVAE updates BM quadratic_coef; uncoupled ablation keeps it zero."""
        for prior_type in ("bm", "rbm"):
            for coupled in (True, False):
                with self.subTest(prior_type=prior_type, coupled=coupled):
                    cfg = self.models.BilateralModelConfig(
                        compound_input_dim=32,
                        protein_input_dim=24,
                        hidden_dim=16,
                        latent_dim=8,
                        dropout=0.0,
                        prior_type=prior_type,
                        coupled=coupled,
                    )
                    model = self.models.BilateralQBMVAE(cfg)
                    sampler = self.samplers.LocalBoltzmannSampler(
                        num_reads=8, num_sweeps=5, seed=7
                    )
                    xc = torch.rand(6, 32)
                    xp = torch.rand(6, 24)
                    neg_c, neg_p = model.sample_priors(sampler)
                    self.assertEqual(neg_c.shape, (8, 8))
                    self.assertEqual(neg_p.shape, (8, 8))

                    out = model(xc, xp, neg_c, neg_p)
                    self.assertEqual(out["logits"].shape, (6,))
                    self.assertTrue(torch.isfinite(out["kl_loss"]))
                    self.assertTrue(torch.isfinite(out["bm_loss"]))

                    # BM objective must not leak gradients back into encoder parameters.
                    model.zero_grad()
                    out["bm_loss"].backward()
                    for param in model.encoder_decoder_parameters():
                        self.assertIsNone(param.grad)
                    if coupled:
                        self.assertIsNotNone(model.compound_bm.quadratic_coef.grad)
                    else:
                        self.assertFalse(model.compound_bm.quadratic_coef.requires_grad)
                        self.assertEqual(
                            float(model.compound_bm.quadratic_coef.abs().sum().item()),
                            0.0,
                        )

    def test_pure_pytorch_gin_and_cnn_respect_padding_masks(self):
        """Padding positions must not alter GIN or GatedProteinCNN representations."""
        torch.manual_seed(0)
        gin = self.models.PurePyTorchGIN(in_dim=8, hidden_dim=8, out_dim=6, dropout=0.0)
        gin.eval()
        h1 = torch.randn(2, 5, 8)
        h2 = h1.clone()
        h2[0, 3:] = 999.0  # Garbage values in masked padding positions.
        adj = torch.eye(5).unsqueeze(0).repeat(2, 1, 1)
        adj[0, 0, 1] = adj[0, 1, 0] = 1.0
        mask = torch.tensor(
            [[True, True, True, False, False], [True, True, True, True, True]]
        )
        torch.testing.assert_close(gin(h1, adj, mask), gin(h2, adj, mask), atol=1e-6, rtol=1e-6)

        cnn = self.models.GatedProteinCNN(in_dim=8, hidden_dim=6, kernel_size=3, dropout=0.0)
        cnn.eval()
        p1 = torch.randn(2, 6, 8)
        p2 = p1.clone()
        p2[0, 4:] = -500.0
        pmask = torch.tensor(
            [[True, True, True, True, False, False], [True, True, True, True, True, True]]
        )
        # Note: conv receptive field crosses boundary only into masked-zeroed inputs.
        torch.testing.assert_close(cnn(p1, pmask), cnn(p2, pmask), atol=1e-6, rtol=1e-6)

    def test_leak_free_splits_and_training_interaction_matrix(self):
        """Train/val/test splits must be disjoint; cold_compound isolates compounds."""
        bundle = self.data.generate_synthetic_cpi_dataset(num_pairs=200, seed=1)
        tr, va, te = self.data.split_cpi_indices(bundle, "random_pair", seed=1)
        self.assertEqual(len(set(tr) & set(va)), 0)
        self.assertEqual(len(set(tr) & set(te)), 0)
        self.assertEqual(len(set(va) & set(te)), 0)
        self.assertEqual(len(tr) + len(va) + len(te), len(bundle.labels))

        tr_c, va_c, te_c = self.data.split_cpi_indices(bundle, "cold_compound", seed=1)
        tr_compounds = set(bundle.compound_ids[tr_c].tolist()) | set(
            bundle.compound_ids[va_c].tolist()
        )
        te_compounds = set(bundle.compound_ids[te_c].tolist())
        self.assertEqual(len(tr_compounds & te_compounds), 0)

        # Training matrix must contain zero test positives.
        mat = self.data.build_training_interaction_matrix(bundle, tr_c)
        for idx in te_c:
            if bundle.labels[idx] == 1:
                self.assertEqual(mat[bundle.compound_ids[idx], bundle.protein_ids[idx]], 0.0)

    def test_end_to_end_benchmark_cli_smoke(self):
        """CLI benchmark runs all three models + end-to-end classifier offline cleanly."""
        with tempfile.TemporaryDirectory() as tmp:
            args = self.benchmark.parse_args(
                [
                    "--dataset",
                    "synthetic",
                    "--synthetic-pairs",
                    "120",
                    "--model",
                    "all",
                    "--mode",
                    "end_to_end",
                    "--sampler",
                    "local_sa",
                    "--seeds",
                    "7",
                    "--epochs",
                    "3",
                    "--e2e-epochs",
                    "2",
                    "--hidden-dim",
                    "16",
                    "--latent-dim",
                    "8",
                    "--num-reads",
                    "8",
                    "--num-sweeps",
                    "4",
                    "--output-dir",
                    tmp,
                ]
            )
            summary = self.benchmark.run_benchmark(args)
            summary_file = Path(tmp) / "summary_synthetic_random_pair.json"
            self.assertTrue(summary_file.exists())
            loaded = json.loads(summary_file.read_text(encoding="utf-8"))
            for key in ("bivae", "bernvae", "qbmvae"):
                self.assertIn(key, loaded["models"])
                auc = loaded["models"][key]["summary"]["auc"]["mean"]
                e2e_auc = loaded["models"][key]["end_to_end_summary"]["auc"]["mean"]
                self.assertTrue(0.0 <= auc <= 1.0)
                self.assertTrue(0.0 <= e2e_auc <= 1.0)
            self.assertGreater(
                loaded["models"]["qbmvae"]["runs"][0]["bm_stats"]["compound_coupling_fro"],
                0.0,
            )


if __name__ == "__main__":
    unittest.main()
