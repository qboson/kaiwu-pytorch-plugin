"""Molecular t-SNE reports handle small sampled data sets."""
import importlib
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("matplotlib")
pytest.importorskip("sklearn")
@pytest.fixture(params=["cim_sa", "sqa"])
def plots(request, monkeypatch):
    prefix = "qc_mol_design"
    saved = {k: v for k, v in sys.modules.items()
             if k == prefix or k.startswith(prefix + ".")}
    for name in saved:
        sys.modules.pop(name)
    root = Path(__file__).resolve().parents[1] / "example/molecular_design" / request.param
    monkeypatch.syspath_prepend(str(root))
    try:
        with warnings.catch_warnings():
            module = importlib.import_module("qc_mol_design.evaluation.visualization")
            try:
                yield module
            finally:
                module.plt.close("all")
    finally:
        for name in list(sys.modules):
            if name == prefix or name.startswith(prefix + "."):
                sys.modules.pop(name)
        sys.modules.update(saved)




@pytest.mark.parametrize("n_train,n_gen,cap", [(1, 1, 2000), (10, 10, 2000), (20, 20, 4), (20, 20, 2000)])
def test_small_tsne_writes_real_plot(plots, tmp_path, monkeypatch, n_train, n_gen, cap):
    import sklearn.manifold
    original = sklearn.manifold.TSNE
    used = []
    def construct(**kwargs):
        used.append(kwargs["perplexity"])
        return original(**kwargs)
    monkeypatch.setattr(sklearn.manifold, "TSNE", construct)
    rng = np.random.default_rng(42)
    output = tmp_path / "tsne.png"
    plots.plot_tsne(rng.normal(size=(n_train, 4)), rng.normal(size=(n_gen, 4)),
                    np.arange(n_gen), save_path=str(output), max_points=cap)
    count = min(n_train, cap) + min(n_gen, cap // 2)
    assert used == [min(30, count - 1)]
    assert output.read_bytes().startswith(b"\x89PNG")
    assert not plots.plt.get_fignums()

@pytest.mark.parametrize("count", [0, 1])
def test_too_few_tsne_points_fail_clearly(plots, tmp_path, count):
    output = tmp_path / "no.png"
    with pytest.raises(ValueError, match="at least two"):
        plots.plot_tsne(np.zeros((count, 4)), np.zeros((0, 4)), np.zeros(0),
                        save_path=str(output))
    assert not output.exists()
    assert not plots.plt.get_fignums()
