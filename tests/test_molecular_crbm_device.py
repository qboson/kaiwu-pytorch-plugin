"""Conditioned BM coefficients stay on CPU under different default devices."""

from pathlib import Path
import runpy
import sys
from types import ModuleType

import pytest
import torch


@pytest.mark.parametrize("variant", ["cim_sa", "sqa"])
@pytest.mark.parametrize("default_device", [
    "meta",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(),
                                                 reason="CUDA unavailable")),
])
def test_conditioned_bm_builds_cpu_snapshot(variant, default_device, monkeypatch):
    root = Path(__file__).resolve().parents[1] / "example/rbm_molecular_design"
    package = root / variant / "qc_mol_design"
    cfg = runpy.run_path(str(package / "config.py"))["CFG"]
    config = ModuleType("qc_mol_design.config")
    config.CFG = cfg
    monkeypatch.setitem(sys.modules, "qc_mol_design.config", config)
    crbm = runpy.run_path(str(package / "models/crbm.py"))["CRBM"]()
    device = "cuda" if default_device == "cuda" else "cpu"
    crbm.to(device)
    fingerprint = torch.zeros(cfg.fp_dim, device=device)
    expected = crbm.conditioned_bm(fingerprint)

    with torch.device(default_device):
        snapshot = crbm.conditioned_bm(fingerprint)

    assert snapshot.quadratic_coef.device.type == "cpu"
    assert snapshot.linear_bias.device.type == "cpu"
    torch.testing.assert_close(snapshot.quadratic_coef, expected.quadratic_coef)
    torch.testing.assert_close(snapshot.linear_bias, expected.linear_bias)
