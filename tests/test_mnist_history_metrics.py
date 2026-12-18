"""Plot histories by meaning, independently of dictionary insertion order."""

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


def test_metric_order_and_recorded_epochs(helpers):
    first = SimpleNamespace(epoch=[7, 8], history={"loss": [3., 2.], "acc": [.5, .6]})
    second = SimpleNamespace(epoch=[7, 8, 9], history={"acc": [.7, .8, .9], "loss": [4., 3., 2.]})
    helpers.plot_compare_histories([first, second], ["first", "second"])
    loss, accuracy = plt.gcf().axes
    for axis, key in [(loss, "loss"), (accuracy, "acc")]:
        lines = {line.get_label(): line for line in axis.lines}
        np.testing.assert_array_equal(lines["second"].get_ydata(), second.history[key])
        np.testing.assert_array_equal(lines["second"].get_xdata(), second.epoch)
        assert axis.get_xlim()[1] >= 9
    assert loss.get_ylim()[1] >= 4


def test_extra_metrics_are_not_compared_by_position(helpers):
    history = SimpleNamespace(epoch=[0, 1], history={"loss": [2., 1.], "accuracy": [.4, .7]})
    other = SimpleNamespace(epoch=[0, 1], history={"lr": [.1, .1], "loss": [4., 2.], "acc": [.2, .5]})
    helpers.plot_compare_histories([history, other], ["a", "b"])
    np.testing.assert_allclose(plt.gcf().axes[1].lines[0].get_ydata(), [.4, .7])
    loss_only = SimpleNamespace(epoch=[0, 1], history={"loss": [4., 2.]})
    helpers.plot_compare_histories([loss_only], ["a"], plot_accuracy=False)
    assert len(plt.gcf().axes) == 1
