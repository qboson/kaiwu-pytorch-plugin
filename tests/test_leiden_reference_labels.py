"""A requested reference partition must survive benchmark clustering."""

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import pandas as pd
import pytest


@pytest.fixture
def benchmark(monkeypatch):
    path = Path(__file__).resolve().parents[1] / "example/qvae_cell/evaluate_benchmark.py"
    spec = importlib.util.spec_from_file_location("cell_benchmark", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "anndata", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "scanpy", SimpleNamespace())
    spec.loader.exec_module(module)
    return module


def test_leiden_does_not_replace_labels_or_other_partitions(benchmark):
    reference = pd.DataFrame({"leiden_r1": [0, 0, 1, 1], "leiden_r1_1": [4, 5, 6, 7]})
    data = SimpleNamespace(obs=reference.copy())

    def leiden(adata, *, key_added, **kwargs):
        adata.obs[key_added] = [0, 1, 0, 1]

    benchmark.sc.pp = SimpleNamespace(neighbors=lambda *args, **kwargs: None)
    benchmark.sc.tl = SimpleNamespace(leiden=leiden)
    scores = benchmark.evaluate_clustering(data, "X_qvae", "leiden_r1", [1.0, 2.0], 2, 42)

    assert scores["ARI"].tolist() == pytest.approx([-0.5, -0.5])
    pd.testing.assert_frame_equal(data.obs[reference.columns], reference)
    assert "leiden_r2" in data.obs
