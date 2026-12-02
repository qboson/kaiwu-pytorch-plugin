"""Validation reconstruction leaves training randomness untouched."""

from pathlib import Path
import math
import sys

import pytest
import torch


class FixedFingerprint(torch.nn.Module):
    def forward(self, features, *_args):
        return features


@pytest.mark.parametrize("source", ["sqa", "cim_sa"])
@pytest.mark.parametrize("trainer_kind", ["cd", "qc"])
def test_validation_is_repeated_without_consuming_the_training_rng(
    monkeypatch, source, trainer_kind
):
    pytest.importorskip("tqdm")
    example = Path(__file__).resolve().parents[1] / "example" / "molecular_design"
    monkeypatch.syspath_prepend(str(example / source))
    old_modules = {
        name: sys.modules.pop(name)
        for name in list(sys.modules)
        if name == "qc_mol_design" or name.startswith("qc_mol_design.")
    }
    try:
        from qc_mol_design.config import CFG
        from qc_mol_design.models.crbm import CRBM
        from qc_mol_design.training import cd_trainer, qc_trainer

        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        monkeypatch.setattr(CFG, "epochs", 2)
        monkeypatch.setattr(CFG, "n_hidden", 3)
        monkeypatch.setattr(CFG, "fp_dim", 4)
        monkeypatch.setattr(cd_trainer, "_cd_step", lambda *args: 0.0)
        monkeypatch.setattr(cd_trainer, "_train_property_predictor", lambda *args: [])
        monkeypatch.setattr(qc_trainer, "_qc_step", lambda *args, **kwargs: 0.0)
        monkeypatch.setattr(qc_trainer, "_train_property_predictor", lambda *args: [])
        cls = cd_trainer.CDTrainer if trainer_kind == "cd" else qc_trainer.QCTrainer
        trainer = cls(FixedFingerprint(), CRBM(), torch.nn.Linear(1, 1))
        labels = torch.zeros(4, CFG.n_vis)
        labels[:, CFG.prop_offsets] = 1
        fingerprint = torch.ones(4, CFG.fp_dim)
        batches = [(fingerprint, fingerprint, fingerprint, labels, None)] * 2
        original_rng = torch.get_rng_state()
        history = trainer.train(batches, batches)
        assert torch.equal(torch.get_rng_state(), original_rng)
        first, second = (row["val_free_energy_difference"] for row in history)
        assert math.isfinite(first)
        assert first == second
    finally:
        for module in list(sys.modules):
            if module == "qc_mol_design" or module.startswith("qc_mol_design."):
                sys.modules.pop(module)
        sys.modules.update(old_modules)
