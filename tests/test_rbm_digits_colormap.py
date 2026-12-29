"""Check that rendering RBM diagnostics leaves unrelated plots alone."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("matplotlib")
pytest.importorskip("seaborn")


def test_training_previews_keep_the_callers_colormap(monkeypatch):
    """Show grayscale diagnostics without changing the next image's colors."""
    source = Path(__file__).resolve().parents[1] / "example/rbm_digits/rbm_digits.py"
    spec = importlib.util.spec_from_file_location("rbm_digits_preview", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class Sampler:
        def solve(self, matrix):
            return np.ones((20, len(matrix)))

    monkeypatch.setattr(module, "SimulatedAnnealingOptimizer", lambda **kwargs: Sampler())
    runner = module.RBMRunner(n_components=2, n_iter=1, verbose=True, plot_img=True)
    plt = module.plt
    previews = []

    def record_preview():
        figure = plt.gcf()
        previews.extend(image.get_cmap().name for ax in figure.axes for image in ax.images)
        plt.close(figure)

    monkeypatch.setattr(plt, "show", record_preview)
    with plt.rc_context({"image.cmap": "plasma"}):
        runner.fit(np.zeros((2, 64), dtype=np.float32))
        assert previews == ["gray", "gray", "gray"]
        figure, axis = plt.subplots()
        try:
            assert axis.imshow([[0, 1]]).get_cmap().name == "plasma"
        finally:
            plt.close(figure)
