"""Fingerprint helpers preserve their documented shape for empty inputs."""
import importlib
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("rdkit")

@pytest.fixture(params=["cim_sa", "sqa"])
def fingerprints(request, monkeypatch):
    prefix = "qc_mol_design"
    saved = {k: v for k, v in sys.modules.items()
             if k == prefix or k.startswith(prefix + ".")}
    for name in saved:
        sys.modules.pop(name)
    root = Path(__file__).resolve().parents[1] / "example/molecular_design" / request.param
    monkeypatch.syspath_prepend(str(root))
    try:
        with warnings.catch_warnings():
            module = importlib.import_module("qc_mol_design.baselines.fingerprint_models")
            yield module
    finally:
        for name in list(sys.modules):
            if name == prefix or name.startswith(prefix + "."):
                sys.modules.pop(name)
        sys.modules.update(saved)





@pytest.mark.parametrize("method,width", [("compute_ecfp", 2048), ("compute_ecfp", 64),
                                         ("compute_maccs", 512), ("compute_maccs", 167)])
def test_empty_fingerprint_shape(fingerprints, method, width):
    result = getattr(fingerprints, method)([], nbits=width)
    assert result.shape == (0, width)
    assert result.dtype == np.float32

@pytest.mark.parametrize("method,width", [("compute_ecfp", 64), ("compute_maccs", 512)])
def test_nonempty_fingerprints_match_rdkit(fingerprints, method, width):
    from rdkit import Chem
    from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
    smiles = ["CCO", "c1ccccc1"]
    result = getattr(fingerprints, method)(smiles, nbits=width)
    assert result.shape == (2, width)
    assert result.dtype == np.float32
    for i, text in enumerate(smiles):
        mol = Chem.MolFromSmiles(text)
        if method == "compute_ecfp":
            expected = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=width).GetFingerprintAsNumPy(mol)
        else:
            expected = np.zeros(width, dtype=np.float32)
            expected[:167] = np.asarray(MACCSkeys.GenMACCSKeys(mol))
        np.testing.assert_array_equal(result[i], expected)
