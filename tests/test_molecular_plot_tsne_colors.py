"""Regression tests verifying plot_tsne keeps property colors aligned with points."""

import importlib.util
from pathlib import Path
from unittest.mock import patch
import warnings

import matplotlib.axes
import numpy as np
import pandas as pd
import pytest

_ROOT = Path(__file__).resolve().parents[1]


def _load_visualization_module(variant: str):
    path = (
        _ROOT
        / "example"
        / "molecular_design"
        / variant
        / "qc_mol_design"
        / "evaluation"
        / "visualization.py"
    )
    spec = importlib.util.spec_from_file_location(
        f"_qc_mol_design_vis_{variant}", path
    )
    module = importlib.util.module_from_spec(spec)
    # visualization.py calls warnings.filterwarnings("ignore") at import time;
    # keep that isolated so later pytest tests still observe expected warnings.
    with warnings.catch_warnings():
        warnings.simplefilter("always")
        spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("variant", ["cim_sa", "sqa"])
def test_plot_tsne_aligns_colors_with_permuted_points(tmp_path, variant: str) -> None:
    vis = _load_visualization_module(variant)
    np.random.seed(0)
    latent_train = np.zeros((20, 4))
    latent_generated = np.arange(20, dtype=float)[:, None] * np.ones((1, 4))
    gen_props = np.arange(20, dtype=float)

    choices = []
    captured = {}
    orig_choice = np.random.choice
    orig_scatter = matplotlib.axes.Axes.scatter

    def spy_choice(*args, **kwargs):
        result = orig_choice(*args, **kwargs)
        choices.append(result)
        return result

    def spy_scatter(self, x, y, *args, **kwargs):
        if "cmap" in kwargs:
            captured["c"] = np.asarray(kwargs["c"])
        return orig_scatter(self, x, y, *args, **kwargs)

    out_path = tmp_path / "fig2.png"
    with patch("numpy.random.choice", side_effect=spy_choice), patch.object(
        matplotlib.axes.Axes, "scatter", spy_scatter
    ):
        vis.plot_tsne(
            latent_train,
            latent_generated,
            gen_props,
            save_path=str(out_path),
            max_points=2000,
        )

    gen_idx = choices[1]
    assert not np.array_equal(gen_idx, np.arange(20))
    assert np.array_equal(captured["c"], gen_props[gen_idx])
    assert out_path.exists()


@pytest.mark.parametrize("variant", ["cim_sa", "sqa"])
def test_plot_tsne_aligns_colors_when_subsampling_series(
    tmp_path, variant: str
) -> None:
    vis = _load_visualization_module(variant)
    np.random.seed(1)
    latent_train = np.zeros((25, 4))
    latent_generated = np.arange(30, dtype=float)[:, None] * np.ones((1, 4))
    gen_props = pd.Series(np.linspace(0.1, 0.9, 30), index=range(100, 130))

    choices = []
    captured = {}
    orig_choice = np.random.choice
    orig_scatter = matplotlib.axes.Axes.scatter

    def spy_choice(*args, **kwargs):
        result = orig_choice(*args, **kwargs)
        choices.append(result)
        return result

    def spy_scatter(self, x, y, *args, **kwargs):
        if "cmap" in kwargs:
            captured["c"] = np.asarray(kwargs["c"])
        return orig_scatter(self, x, y, *args, **kwargs)

    out_path = tmp_path / "fig2_subsampled.png"
    with patch("numpy.random.choice", side_effect=spy_choice), patch.object(
        matplotlib.axes.Axes, "scatter", spy_scatter
    ):
        vis.plot_tsne(
            latent_train,
            latent_generated,
            gen_props,
            save_path=str(out_path),
            max_points=40,
        )

    gen_idx = choices[1]
    assert len(captured["c"]) == 20
    assert np.array_equal(captured["c"], gen_props.to_numpy()[gen_idx])
    assert out_path.exists()


@pytest.mark.parametrize("variant", ["cim_sa", "sqa"])
def test_plot_tsne_rejects_mismatched_gen_props_length(
    tmp_path, variant: str
) -> None:
    vis = _load_visualization_module(variant)
    latent_train = np.zeros((20, 4))
    latent_generated = np.ones((20, 4))
    gen_props = np.arange(5, dtype=float)

    with pytest.raises(ValueError, match="gen_props length"):
        vis.plot_tsne(
            latent_train,
            latent_generated,
            gen_props,
            save_path=str(tmp_path / "fig2_bad.png"),
        )
