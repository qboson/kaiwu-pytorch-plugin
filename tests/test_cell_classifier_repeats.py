"""Aggregate multiple seeded classifier splits without changing the default schema."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest


def test_repeated_holdout_reports_deterministic_means_and_std(monkeypatch):
    pytest.importorskip("scanpy", exc_type=ImportError)
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from example.qvae_cell import evaluate_benchmark as benchmark

    adata = SimpleNamespace(
        obs=pd.DataFrame({"label": ["a", "b", "b", "a", None]}),
        obsm={"embed": np.arange(10).reshape(5, 2)},
    )
    seeds = []

    def score(x, y, test_size, seed, max_iter):
        np.testing.assert_array_equal(x, adata.obsm["embed"][:4])
        np.testing.assert_array_equal(y, [0, 1, 1, 0])
        assert (test_size, max_iter) == (.5, 100)
        seeds.append(seed)
        return {"accuracy": np.random.default_rng(seed).random()}

    monkeypatch.setattr(benchmark, "_classifier_holdout_scores", score)
    args = (adata, "embed", "label", .5, 12, 100)
    out = benchmark.evaluate_classifier(*args, repeats=3)
    assert len(set(seeds)) == 3
    values = [np.random.default_rng(seed).random() for seed in seeds]
    assert seeds[0] == 12
    assert out.loc[0, "accuracy"] == pytest.approx(np.mean(values))
    assert out.loc[0, "accuracy_std"] == pytest.approx(np.std(values))
    assert out.loc[0, "classifier_repeats"] == 3
    pd.testing.assert_frame_equal(benchmark.evaluate_classifier(*args, repeats=3), out)
    original = benchmark.evaluate_classifier(*args)
    assert "accuracy_std" not in original
    assert original.loc[0, "accuracy"] == values[0]
