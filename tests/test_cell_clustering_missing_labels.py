"""Exclude missing reference labels and cluster assignments pairwise."""

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest


@pytest.fixture
def compute_metrics(monkeypatch):
    pytest.importorskip("scanpy", exc_type=ImportError)
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from example.qvae_cell.evaluate_benchmark import compute_clustering_metrics
    return compute_clustering_metrics


def test_clustering_agreement_uses_only_annotated_assigned_rows(compute_metrics):
    adata = SimpleNamespace(obs=pd.DataFrame({
        "truth": pd.Categorical(["a", "a", "nan", "nan", None, "a", "b"]),
        "cluster": ["x", "x", "y", "y", "x", None, None],
    }))
    original = adata.obs.copy()
    row = compute_metrics(adata, "truth", "cluster")
    assert row["n_cells_scored"] == 4
    assert row["n_clusters"] == 2
    assert all(row[name] == pytest.approx(1.) for name in ("ARI", "AMI", "NMI", "Homogeneity", "FMI"))
    pd.testing.assert_frame_equal(adata.obs, original)


def test_clustering_metrics_require_at_least_one_label_pair(compute_metrics):
    adata = SimpleNamespace(obs=pd.DataFrame({"truth": ["a", None], "cluster": [None, "x"]}))
    with pytest.raises(ValueError, match="non-missing label and cluster pairs"):
        compute_metrics(adata, "truth", "cluster")
