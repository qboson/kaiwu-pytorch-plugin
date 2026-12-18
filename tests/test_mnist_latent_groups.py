"""Every input sample should appear in every requested latent scatter panel."""

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pytest


@pytest.fixture
def helpers(monkeypatch):
    pytest.importorskip("torchvision")
    path = Path(__file__).resolve().parents[1] / "example/qvae_mnist/utils/helpers.py"
    spec = importlib.util.spec_from_file_location("mnist_helpers", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "gif", SimpleNamespace(frame=lambda fn: fn))
    monkeypatch.setitem(sys.modules, "imageio", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "torchmetrics.image.fid",
                        SimpleNamespace(FrechetInceptionDistance=None))
    spec.loader.exec_module(module)
    before = set(plt.get_fignums())
    try:
        yield module
    finally:
        for number in set(plt.get_fignums()) - before:
            plt.close(number)


@pytest.mark.parametrize("dimensions, labels", [(0, ["bird", "ant", "bird"]), (2, [42, 10, 42])])
def test_groups_cover_input_rows(helpers, monkeypatch, tmp_path, dimensions, labels):
    caller = plt.figure()
    saved = []
    monkeypatch.setattr(plt.Figure, "savefig", lambda fig, *args, **kwargs: saved.append(fig))
    points = np.array([[0., 1.], [2., 3.], [4., 5.]])
    helpers.plot_latent_space(points, labels, str(tmp_path / "latent"), dimensions)
    assert len(saved) == 1
    assert len(saved[0].axes) == (dimensions or 1) ** 2
    for index, ax in enumerate(saved[0].axes):
        x, y = divmod(index, dimensions) if dimensions else (0, 1)
        groups = {group.get_label(): group.get_offsets() for group in ax.collections}
        assert set(groups) == set(map(str, labels))
        np.testing.assert_allclose(groups[str(labels[0])], points[[0, 2]][:, [x, y]])
        np.testing.assert_allclose(groups[str(labels[1])], points[[1]][:, [x, y]])
    assert plt.fignum_exists(caller.number)
    assert not plt.fignum_exists(saved[0].number)


def test_short_label_vector_is_not_silently_truncated(helpers, tmp_path):
    output = tmp_path / "latent"
    with pytest.raises(ValueError, match="one label"):
        helpers.plot_latent_space(np.ones((2, 2)), [0], str(output))
    assert not output.with_suffix(".pdf").exists()
