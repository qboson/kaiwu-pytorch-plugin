"""PCA baselines must respect Scanpy's effective feature selection."""

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

anndata = pytest.importorskip("anndata")
pytest.importorskip("scanpy")


@pytest.fixture
def benchmark():
    path = (Path(__file__).resolve().parents[1]
            / "example/qvae_cell/evaluate_benchmark.py")
    spec = importlib.util.spec_from_file_location("cell_pca_benchmark", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def expression_data(n_obs=100, n_vars=100, n_hvg=None, storage="dense"):
    """Use deterministic nondegenerate expression values for actual PCA."""
    values = np.random.default_rng(42).normal(size=(n_obs, n_vars)).astype(np.float32)
    data = anndata.AnnData(sparse.csr_matrix(values) if storage == "csr" else values)
    if n_hvg is not None:
        data.var["highly_variable"] = np.arange(n_vars) < n_hvg
    return data


@pytest.mark.parametrize("storage", ["dense", "csr"])
def test_pca_dimensions_respect_highly_variable_genes(benchmark, storage):
    data = expression_data(n_hvg=10, storage=storage)

    benchmark.maybe_add_pca(data)

    assert data.obsm["X_pca"].shape == (100, 9)
    assert np.isfinite(data.obsm["X_pca"]).all()
    assert data.uns["pca"]["params"]["use_highly_variable"]
    np.testing.assert_array_equal(data.var["highly_variable"], np.arange(100) < 10)


@pytest.mark.parametrize("n_obs,n_vars,n_comps", [(100, 100, 50), (8, 100, 7)])
def test_pca_without_gene_mask_retains_existing_bounds(benchmark, n_obs, n_vars, n_comps):
    data = expression_data(n_obs=n_obs, n_vars=n_vars)

    benchmark.maybe_add_pca(data)

    assert data.obsm["X_pca"].shape == (n_obs, n_comps)
    assert np.isfinite(data.obsm["X_pca"]).all()


@pytest.mark.parametrize("n_hvg", [0, 1, 2])
def test_pca_skips_when_selected_genes_are_too_few(benchmark, n_hvg):
    data = expression_data(n_hvg=n_hvg)

    benchmark.maybe_add_pca(data)

    assert "X_pca" not in data.obsm


def test_pca_reuses_existing_representation(benchmark):
    data = expression_data(n_hvg=10)
    previous = np.ones((100, 3), dtype=np.float32)
    data.obsm["X_pca"] = previous

    benchmark.maybe_add_pca(data)

    assert data.obsm["X_pca"] is previous


def test_dpt_cli_accepts_hvg_annotated_h5ad(benchmark, tmp_path, monkeypatch):
    data = expression_data(n_hvg=10)
    data.obs["cell_type"] = ["root"] * 10 + ["other"] * 90
    data.obsm["X_qvae"] = np.random.default_rng(43).normal(size=(100, 3))
    source = tmp_path / "cells.h5ad"
    data.write_h5ad(source)
    output = tmp_path / "results"
    monkeypatch.setattr(sys, "argv", [
        "evaluate_benchmark.py", "--h5ad", str(source), "--label-key", "cell_type",
        "--metrics", "dpt", "--root-cell-type", "root", "--n-neighbors", "5",
        "--output-dir", str(output),
    ])

    benchmark.main()

    result = pd.read_csv(output / "X_qvae_dpt_metrics.csv")
    assert len(result) == 1
    assert np.isfinite(result.loc[0, "kendall_tau_vs_X_pca"])
    assert (output / "X_qvae_benchmark_summary.csv").is_file()
