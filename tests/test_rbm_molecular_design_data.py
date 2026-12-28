"""Regression tests for the restored rbm_molecular_design qc_mol_design.data package."""
import importlib
from importlib.util import find_spec
from pathlib import Path
import shutil
import subprocess
import sys
import types

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("cim_sa", "sqa")

EXPECTED_PUBLIC_EXPORTS = (
    "load_zinc12k",
    "split_dataset",
    "discretize",
    "make_label_vector",
    "atom_features",
    "mol_to_graph",
    "graph_from_atoms_adj",
    "MoleculeDataset",
    "collate_graphs",
    "make_dataloader",
    "ReferenceMolecule",
    "load_reference_manifest",
    "select_references",
    "manifest_sha256",
)


class _MiniIloc:
    def __init__(self, rows):
        self._rows = rows

    def __getitem__(self, item):
        if isinstance(item, slice):
            return _MiniDataFrame(self._rows[item])
        return _MiniDataFrame([self._rows[int(i)] for i in item])


class _MiniDataFrame:
    def __init__(self, data):
        if isinstance(data, dict):
            keys = list(data.keys())
            n_rows = len(data[keys[0]]) if keys else 0
            self._rows = [{k: data[k][i] for k in keys} for i in range(n_rows)]
        else:
            self._rows = list(data)

    def __len__(self) -> int:
        return len(self._rows)

    @property
    def iloc(self) -> _MiniIloc:
        return _MiniIloc(self._rows)

    def reset_index(self, drop: bool = False) -> "_MiniDataFrame":
        del drop
        return _MiniDataFrame(self._rows)

    def sample(self, frac: float = 1.0, random_state: int | None = None) -> "_MiniDataFrame":
        rng = np.random.default_rng(random_state)
        n = int(round(len(self._rows) * frac))
        idx = rng.permutation(len(self._rows))[:n]
        return _MiniDataFrame([self._rows[int(i)] for i in idx])


from contextlib import contextmanager


@contextmanager
def _data_package_context(variant: str, monkeypatch: pytest.MonkeyPatch):
    if find_spec("pandas") is None:
        pd_stub = types.ModuleType("pandas")
        pd_stub.DataFrame = _MiniDataFrame
        pd_stub.Series = list
        monkeypatch.setitem(sys.modules, "pandas", pd_stub)
    if find_spec("tqdm") is None:
        tqdm_stub = types.ModuleType("tqdm")
        tqdm_stub.tqdm = lambda iterable, **_kwargs: iterable
        monkeypatch.setitem(sys.modules, "tqdm", tqdm_stub)

    pkg_root = str(REPO_ROOT / "example" / "rbm_molecular_design" / variant)
    saved_modules = {
        name: mod
        for name, mod in list(sys.modules.items())
        if name == "qc_mol_design" or name.startswith("qc_mol_design.")
    }
    for name in saved_modules:
        sys.modules.pop(name, None)
    sys.path.insert(0, pkg_root)
    try:
        yield importlib.import_module("qc_mol_design.data")
    finally:
        sys.path.remove(pkg_root)
        for name in list(sys.modules):
            if name == "qc_mol_design" or name.startswith("qc_mol_design."):
                sys.modules.pop(name, None)
        sys.modules.update(saved_modules)


@pytest.mark.parametrize("variant", VARIANTS)
def test_data_package_files_exist_and_are_not_gitignored(variant: str):
    data_dir = REPO_ROOT / "example" / "rbm_molecular_design" / variant / "qc_mol_design" / "data"
    expected_files = ("__init__.py", "featurizer.py", "loader.py", "references.py")
    for filename in expected_files:
        file_path = data_dir / filename
        assert file_path.is_file(), f"Missing source file: {file_path}"

    if shutil.which("git") and (REPO_ROOT / ".git").exists():
        rel_paths = [
            f"example/rbm_molecular_design/{variant}/qc_mol_design/data/{fn}"
            for fn in expected_files
        ]
        proc = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "check-ignore", *rel_paths],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 1, (
            f"Source files in {data_dir} must not be ignored by .gitignore, "
            f"but git check-ignore matched:\n{proc.stdout}"
        )


@pytest.mark.parametrize("variant", VARIANTS)
def test_data_package_imports_and_core_contracts(variant: str, monkeypatch: pytest.MonkeyPatch):
    with _data_package_context(variant, monkeypatch) as data_pkg:
        import pandas as pd

        for symbol in EXPECTED_PUBLIC_EXPORTS:
            assert hasattr(data_pkg, symbol), f"{variant} qc_mol_design.data missing {symbol}"

        df = pd.DataFrame(
            {
                "smiles": [f"C{'C' * i}" for i in range(10)],
                "qed": [0.5] * 10,
                "logp": [1.0] * 10,
                "sas": [2.0] * 10,
            }
        )
        train_df, valid_df, test_df = data_pkg.split_dataset(
            df, n_train=6, n_valid=0, n_test=0, seed=42
        )
        assert (len(train_df), len(valid_df), len(test_df)) == (6, 0, 0)

        train_df2, valid_df2, test_df2 = data_pkg.split_dataset(
            df, n_train=0, n_valid=4, n_test=6, seed=42
        )
        assert (len(train_df2), len(valid_df2), len(test_df2)) == (0, 4, 6)

        with pytest.raises(ValueError, match="non-negative"):
            data_pkg.split_dataset(df, n_train=5, n_valid=-1, n_test=0)

        with pytest.raises(ValueError, match="requested"):
            data_pkg.split_dataset(df, n_train=8, n_valid=3, n_test=0)

        label_vec = data_pkg.make_label_vector(0.5, 1.0, 2.0)
        assert isinstance(label_vec, np.ndarray) and label_vec.ndim == 1
        assert np.isclose(label_vec.sum(), 3.0)
        qed_bin = data_pkg.discretize(0.5, "qed")
        assert isinstance(qed_bin, (int, np.integer)) and qed_bin >= 0
