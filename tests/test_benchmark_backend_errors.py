"""Only missing optional dependencies can be skipped by the benchmark."""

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


@pytest.mark.parametrize("metric", ["scib", "scgraph"])
def test_optional_dependency_and_backend_failure(benchmark, metric, monkeypatch, tmp_path, capsys):
    data = SimpleNamespace(obsm={"X_qvae": object()}, obs={"batch": [], "final_annotation": []})
    monkeypatch.setattr(benchmark.anndata, "read_h5ad", lambda path: data, raising=False)
    monkeypatch.setattr(sys, "argv", ["benchmark", "--metrics", metric,
                                      "--h5ad", str(tmp_path / "input.h5ad")])
    missing = "scib_metrics.benchmark" if metric == "scib" else "scgraph"
    monkeypatch.setitem(sys.modules, missing, None)
    benchmark.main()
    assert "Skipping" in capsys.readouterr().out

    def broken_backend(*args):
        raise RuntimeError("graph computation failed")

    monkeypatch.setattr(benchmark, "evaluate_" + metric, broken_backend)
    with pytest.raises(RuntimeError, match="graph computation failed"):
        benchmark.main()
    assert not list(tmp_path.glob("*.csv"))
