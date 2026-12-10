"""Checkpoint format and device regressions for the strict molecular examples."""

from pathlib import Path
import runpy
import sys

import pytest
import torch


@pytest.fixture(params=["cim_sa", "sqa"])
def load_checkpoint(request, monkeypatch):
    script = (
        Path(__file__).resolve().parents[1] / "example" / "rbm_molecular_design"
        / request.param / "run_generation_strict.py"
    )
    # Each example prepends its source directory when imported.
    monkeypatch.setattr(sys, "path", sys.path.copy())
    return runpy.run_path(str(script))["_load_checkpoint"]


@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"),
)])
def test_strict_checkpoint_restores_state_dicts_and_metadata(load_checkpoint, tmp_path, device):
    gcn = torch.nn.Linear(2, 3)
    crbm = torch.nn.Linear(3, 2)
    path = tmp_path / "model.pt"
    torch.save(
        {
            "format_version": 3,
            "feature_schema": "paper_nine_heavy_atom_onehot_v1",
            "gcn": gcn.state_dict(),
            "crbm": crbm.state_dict(),
        },
        path,
    )

    loaded = load_checkpoint(path, device)

    assert loaded["format_version"] == 3
    assert loaded["feature_schema"] == "paper_nine_heavy_atom_onehot_v1"
    for name, model in (("gcn", gcn), ("crbm", crbm)):
        for key, value in model.state_dict().items():
            assert loaded[name][key].device.type == device
            torch.testing.assert_close(loaded[name][key].cpu(), value)


def test_strict_checkpoint_rejects_object_metadata(load_checkpoint, tmp_path, monkeypatch):
    monkeypatch.delenv("TORCH_FORCE_WEIGHTS_ONLY_LOAD", raising=False)
    monkeypatch.setenv("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    path = tmp_path / "model-with-path-metadata.pt"
    torch.save({"gcn": {"weight": torch.ones(1)}, "metadata": Path("data")}, path)

    with pytest.raises(ValueError, match="weights-only checkpoint"):
        load_checkpoint(path, "cpu")
