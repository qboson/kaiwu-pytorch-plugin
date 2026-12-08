"""Exercise the RBM and DBN reconstruction paths without a display."""

from pathlib import Path
import runpy

import numpy as np
import pytest

from kaiwu.torch_plugin import RestrictedBoltzmannMachine


@pytest.fixture
def plot(monkeypatch, tmp_path):
    """Load the example as it normally runs and keep its results isolated."""
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    pyplot = pytest.importorskip("matplotlib.pyplot")
    pytest.importorskip("seaborn")
    pytest.importorskip("sklearn")
    example = Path(__file__).resolve().parents[1] / "example/dbn_digits"
    monkeypatch.syspath_prepend(str(example))
    monkeypatch.setattr(pyplot, "show", lambda: None)
    visualizer = runpy.run_path(str(example / "supervised_dbn_digits.py"))["RBMVisualizer"]
    try:
        yield visualizer(tmp_path / "results").plot_reconstructed_images, pyplot
    finally:
        pyplot.close("all")


def test_reconstruction_with_a_standalone_rbm(plot):
    draw, pyplot = plot
    rbm = RestrictedBoltzmannMachine(4, 3, device="cpu")
    source = np.array([[0.0, 1.0, 0.0, 1.0]], dtype=np.float32)

    errors = draw(rbm, source, np.array([3]))

    assert errors.shape == (1,)
    assert np.isfinite(errors).all()
    np.testing.assert_array_equal(
        pyplot.gcf().axes[0].images[0].get_array(), source.reshape(2, 2)
    )


def test_reconstruction_keeps_the_requested_dbn_layer(plot):
    draw, _ = plot
    source = np.zeros((1, 4), dtype=np.float32)
    expected_errors = np.zeros(1, dtype=np.float32)

    class RecordingDBN:
        """Record the reconstruction layer passed by the visualizer."""

        def reconstruct(self, batch, layer_index):
            assert layer_index == 2
            np.testing.assert_array_equal(batch, source)
            return batch, expected_errors

    np.testing.assert_array_equal(
        draw(RecordingDBN(), source, np.array([3]), layer_index=2), expected_errors
    )
