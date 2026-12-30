"""Grid dimensions must not change the ordering of visible RBM weights."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from kaiwu.torch_plugin import RestrictedBoltzmannMachine


@pytest.mark.parametrize("grid", [(1, 1), (2, 2)])
def test_weight_grid_preserves_each_hidden_unit(grid, tmp_path, monkeypatch):
    """Display one 8x8 image per hidden unit, including a single-unit model."""
    for package in ("sklearn", "scipy", "matplotlib", "seaborn"):
        pytest.importorskip(package)
    path = Path(__file__).resolve().parents[1] / "example/dbn_digits/supervised_dbn_digits.py"
    monkeypatch.syspath_prepend(str(path.parent))
    spec = importlib.util.spec_from_file_location("dbn_weight_grid", path)
    digits = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(digits)
    monkeypatch.setattr(digits.plt, "show", lambda: None)

    units = grid[0] * grid[1]
    weights = torch.arange(64 * units, dtype=torch.float32).reshape(64, units)
    rbm = RestrictedBoltzmannMachine(64, units, quadratic_coef=weights, device=torch.device("cpu"))
    visualizer = digits.RBMVisualizer(result_dir=tmp_path)
    try:
        visualizer.plot_weights(rbm, grid_shape=grid)
        axes = digits.plt.gcf().axes
        assert len(axes) == units
        for index, axis in enumerate(axes):
            expected = weights[:, index].reshape(8, 8).numpy()
            np.testing.assert_array_equal(axis.images[0].get_array(), expected)
    finally:
        digits.plt.close(digits.plt.gcf())
