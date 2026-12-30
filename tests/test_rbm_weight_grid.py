"""The digits weight plot should include every learned hidden component."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch


@pytest.mark.parametrize("components", [128, 129, 256])
def test_weight_grid_displays_all_components(components, monkeypatch):
    """Check the classifier demo, one extra component and the runner default."""
    for package in ("sklearn", "scipy", "matplotlib", "seaborn"):
        pytest.importorskip(package)
    path = Path(__file__).resolve().parents[1] / "example/rbm_digits/rbm_digits.py"
    spec = importlib.util.spec_from_file_location("digits_weight_plot", path)
    digits = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(digits)
    # Plotting an existing RBM needs no sampler.
    runner = digits.RBMRunner.__new__(digits.RBMRunner)
    runner.n_components = components
    weights = torch.arange(64 * components, dtype=torch.float32).reshape(64, components)
    runner.rbm = digits.RestrictedBoltzmannMachine(
        64, components, quadratic_coef=weights, device="cpu"
    )
    monkeypatch.setattr(digits.plt, "show", lambda: None)
    runner.plot_weights()
    figure = digits.plt.gcf()
    try:
        images = [image for axis in figure.axes for image in axis.images]
        assert len(images) == components
        for index, image in enumerate(images):
            np.testing.assert_array_equal(image.get_array(), weights[:, index].numpy().reshape(8, 8))
        if components == 128:
            np.testing.assert_array_equal(figure.get_size_inches(), [16, 7])
    finally:
        digits.plt.close(figure)
