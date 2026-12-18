"""Unannotated cells must not become synthetic clustering classes or mutate input."""
from importlib.util import find_spec

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.skipif(
    any(find_spec(name) is None for name in ("anndata", "scanpy")),
    reason="requires the single-cell example dependencies",
)


def make_data(labels, clusters=None):
    import anndata

    adata = anndata.AnnData(np.zeros((len(labels), 2), dtype=np.float32))
    adata.obs["label"] = pd.Categorical(labels)
    if clusters is not None:
        adata.obs["cluster"] = pd.Categorical(clusters)
    adata.obsm["X_qvae"] = np.array(
        [[i % 2, (i % 2) * 10] for i in range(len(labels))], dtype=np.float32
    )
    return adata


def test_compute_clustering_metrics_excludes_missing_labels_and_keeps_literal_nan():
    from example.qvae_cell.evaluate_benchmark import compute_clustering_metrics

    labels = ["A", "nan"] * 10 + [None, np.nan, None, np.nan]
    clusters = ["0", "1"] * 10 + ["0", "1", "2", "2"]
    adata = make_data(labels, clusters)
    labeled = adata[:20].copy()

    actual = compute_clustering_metrics(adata, "label", "cluster")
    expected = compute_clustering_metrics(labeled, "label", "cluster")

    assert actual["n_labeled_cells"] == 20
    assert actual["n_missing_labels"] == 4
    assert actual["n_clusters"] == 2
    for key in ("ARI", "AMI", "NMI", "Homogeneity", "FMI"):
        assert actual[key] == pytest.approx(expected[key])


def test_clustering_no_annotations_raises_actionable_error():
    from example.qvae_cell.evaluate_benchmark import (
        compute_clustering_metrics,
        evaluate_clustering,
    )

    adata = make_data([None, np.nan] * 6, ["0", "1"] * 6)
    with pytest.raises(ValueError, match="non-missing"):
        compute_clustering_metrics(adata, "label", "cluster")
    with pytest.raises(ValueError, match="non-missing"):
        evaluate_clustering(adata, "X_qvae", "label", [0.5], 5, 42)


def test_evaluate_clustering_does_not_mutate_input_anndata():
    from example.qvae_cell.evaluate_benchmark import evaluate_clustering

    if find_spec("leidenalg") is None and find_spec("igraph") is None:
        pytest.skip("requires leiden clustering backend")

    labels = ["A", "B"] * 10 + [None, np.nan]
    adata = make_data(labels)
    original_obs = adata.obs.copy()
    original_uns_keys = set(adata.uns.keys())
    original_obsp_keys = set(adata.obsp.keys())

    df = evaluate_clustering(adata, "X_qvae", "label", [0.5], 5, 42)

    assert len(df) == 1
    assert df.loc[0, "n_labeled_cells"] == 20
    assert df.loc[0, "n_missing_labels"] == 2
    pd.testing.assert_frame_equal(adata.obs, original_obs)
    assert set(adata.uns.keys()) == original_uns_keys
    assert set(adata.obsp.keys()) == original_obsp_keys
