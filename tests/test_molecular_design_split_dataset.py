"""Regression tests for split_dataset handling explicit zero and negative split sizes."""
from importlib.util import find_spec, module_from_spec, spec_from_file_location
from pathlib import Path
import sys

import pandas as pd
import pytest

pytestmark = pytest.mark.skipif(
    any(find_spec(name) is None for name in ("pandas", "tqdm")),
    reason="requires pandas and tqdm for molecular_design loader",
)

REPO_ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("cim_sa", "sqa")


def _load_loader_module(variant: str):
    pkg_root = str(REPO_ROOT / "example" / "molecular_design" / variant)
    loader_path = Path(pkg_root) / "qc_mol_design" / "data" / "loader.py"
    saved_modules = {
        name: mod
        for name, mod in list(sys.modules.items())
        if name == "qc_mol_design" or name.startswith("qc_mol_design.")
    }
    for name in saved_modules:
        sys.modules.pop(name, None)
    sys.path.insert(0, pkg_root)
    try:
        spec = spec_from_file_location(f"qc_mol_design_{variant}_loader", loader_path)
        assert spec is not None and spec.loader is not None
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(pkg_root)
        for name in list(sys.modules):
            if name == "qc_mol_design" or name.startswith("qc_mol_design."):
                sys.modules.pop(name, None)
        sys.modules.update(saved_modules)


def _sample_df(n_rows: int = 12) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "smiles": [f"C{'C' * i}" for i in range(n_rows)],
            "qed": [0.5] * n_rows,
            "logp": [1.0] * n_rows,
            "sas": [2.0] * n_rows,
        }
    )


@pytest.mark.parametrize("variant", VARIANTS)
def test_split_dataset_allows_explicit_zero_splits(variant: str):
    loader = _load_loader_module(variant)
    df = _sample_df(10)

    train_df, valid_df, test_df = loader.split_dataset(
        df, n_train=6, n_valid=0, n_test=0, seed=42
    )
    assert len(train_df) == 6
    assert len(valid_df) == 0
    assert len(test_df) == 0

    train_df2, valid_df2, test_df2 = loader.split_dataset(
        df, n_train=0, n_valid=4, n_test=6, seed=42
    )
    assert len(train_df2) == 0
    assert len(valid_df2) == 4
    assert len(test_df2) == 6


@pytest.mark.parametrize("variant", VARIANTS)
def test_split_dataset_rejects_negative_and_oversized_splits(variant: str):
    loader = _load_loader_module(variant)
    df = _sample_df(10)

    with pytest.raises(ValueError, match="non-negative"):
        loader.split_dataset(df, n_train=5, n_valid=-1, n_test=0)

    with pytest.raises(ValueError, match="requested"):
        loader.split_dataset(df, n_train=8, n_valid=3, n_test=0)
