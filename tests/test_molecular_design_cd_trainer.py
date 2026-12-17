"""Regression tests for no-grad execution and empty-input guards in cd_trainer."""

from __future__ import annotations

from contextlib import contextmanager
import importlib
from pathlib import Path
import sys

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("cim_sa", "sqa")


@contextmanager
def _load_cd_modules(variant: str):
    """Import cd_trainer, crbm, config, and predictors for one variant."""
    variant_root = str(REPO_ROOT / "example" / "molecular_design" / variant)
    saved_modules = {
        name: mod
        for name, mod in list(sys.modules.items())
        if name == "qc_mol_design" or name.startswith("qc_mol_design.")
    }
    for name in list(saved_modules):
        sys.modules.pop(name, None)

    sys.path.insert(0, variant_root)
    try:
        config_mod = importlib.import_module("qc_mol_design.config")
        crbm_mod = importlib.import_module("qc_mol_design.models.crbm")
        gcn_mod = importlib.import_module("qc_mol_design.models.graph_conv")
        pred_mod = importlib.import_module("qc_mol_design.models.predictors")
        cd_mod = importlib.import_module("qc_mol_design.training.cd_trainer")
        yield config_mod, crbm_mod, gcn_mod, pred_mod, cd_mod
    finally:
        if variant_root in sys.path:
            sys.path.remove(variant_root)
        for name in list(sys.modules):
            if name == "qc_mol_design" or name.startswith("qc_mol_design."):
                sys.modules.pop(name, None)
        sys.modules.update(saved_modules)


def _make_valid_batch(cfg, batch_size: int = 4):
    y = torch.zeros((batch_size, cfg.n_vis), dtype=torch.float32)
    for offset in cfg.prop_offsets:
        y[:, offset] = 1.0
    f = torch.randn((batch_size, cfg.fp_dim), dtype=torch.float32)
    return y, f


@pytest.mark.parametrize("variant", VARIANTS)
def test_cd_step_runs_gibbs_phases_without_autograd(variant: str, monkeypatch) -> None:
    """_cd_step() must execute positive and negative Gibbs phases under torch.no_grad()."""
    with _load_cd_modules(variant) as (config_mod, crbm_mod, _, _, cd_mod):
        torch.manual_seed(0)
        crbm = crbm_mod.CRBM()
        y0, f = _make_valid_batch(config_mod.CFG, batch_size=3)

        grad_flags = []
        orig_p_h = crbm.p_h_given_yf
        orig_p_y = crbm.p_y_given_hf_logits

        def spy_p_h(y, fp):
            grad_flags.append(torch.is_grad_enabled())
            return orig_p_h(y, fp)

        def spy_p_y(h, fp):
            grad_flags.append(torch.is_grad_enabled())
            return orig_p_y(h, fp)

        monkeypatch.setattr(crbm, "p_h_given_yf", spy_p_h)
        monkeypatch.setattr(crbm, "p_y_given_hf_logits", spy_p_y)

        fe_diff = cd_mod._cd_step(crbm, y0, f, lr=1e-3, k=2, clip=1.0)
        assert isinstance(fe_diff, float)
        assert len(grad_flags) >= 4
        assert all(flag is False for flag in grad_flags)
        assert torch.isfinite(crbm.W).all()


@pytest.mark.parametrize("variant", VARIANTS)
def test_cd_step_rejects_empty_batch_and_invalid_k(variant: str) -> None:
    """Empty batches, mismatched batch sizes, and k < 1 must raise ValueError cleanly."""
    with _load_cd_modules(variant) as (config_mod, crbm_mod, _, _, cd_mod):
        crbm = crbm_mod.CRBM()
        orig_w = crbm.W.detach().clone()

        empty_y = torch.empty((0, config_mod.CFG.n_vis), dtype=torch.float32)
        empty_f = torch.empty((0, config_mod.CFG.fp_dim), dtype=torch.float32)
        with pytest.raises(ValueError, match="non-empty 2D tensors"):
            cd_mod._cd_step(crbm, empty_y, empty_f, lr=1e-3, k=1)

        y3, _ = _make_valid_batch(config_mod.CFG, batch_size=3)
        _, f2 = _make_valid_batch(config_mod.CFG, batch_size=2)
        with pytest.raises(ValueError, match="non-empty 2D tensors"):
            cd_mod._cd_step(crbm, y3, f2, lr=1e-3, k=1)

        y2, f2 = _make_valid_batch(config_mod.CFG, batch_size=2)
        with pytest.raises(ValueError, match="k must be at least 1"):
            cd_mod._cd_step(crbm, y2, f2, lr=1e-3, k=0)

        # Parameters must remain untouched and finite after rejected calls.
        assert torch.equal(crbm.W.detach(), orig_w)


@pytest.mark.parametrize("variant", VARIANTS)
def test_cd_trainer_and_predictor_reject_empty_splits(variant: str) -> None:
    """Empty train/valid loaders or batch lists must raise ValueError instead of logging 0.0."""
    with _load_cd_modules(variant) as (config_mod, crbm_mod, gcn_mod, pred_mod, cd_mod):
        gcn = gcn_mod.NeuralFingerprint()
        crbm = crbm_mod.CRBM()
        pred = pred_mod.MultiPropertyPredictor()
        trainer = cd_mod.CDTrainer(gcn, crbm, pred)

        with pytest.raises(ValueError, match="train_loader and valid_loader must be non-empty"):
            trainer.train([], [])

        with pytest.raises(ValueError, match="train_batches and valid_batches must be non-empty"):
            cd_mod._train_property_predictor(crbm, pred, trainer.pred_optim, [], [], "CD")
