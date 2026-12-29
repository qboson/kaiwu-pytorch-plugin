"""Plotting a negative phase must not consume samples from the next batch."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch


def sequence_sampler(short):
    """Control the frequency of the first bit on each call."""
    draws = []

    def solve(matrix):
        states = np.ones((20, len(matrix)), dtype=np.float32)
        states[:, 1:6] = 2 * ((np.arange(20)[:, None] >> np.arange(5)) & 1) - 1
        states[(10, 20, 0)[len(draws)]:, 0] = -1
        if short and not draws:
            states = states[[0, 10]] if short == 2 else states[[0]]
        draws.append(states)
        return states

    return SimpleNamespace(solve=solve, draws=draws)


@pytest.mark.parametrize(
    "short,width",
    [(0, 64), (2, 64), (0, 16), (1, 16), (0, 15)]
)
def test_display_uses_training_draw(monkeypatch, short, width):
    """A fresh display draw would reverse the second SGD update."""
    for dependency in ("sklearn", "scipy", "seaborn", "matplotlib"):
        pytest.importorskip(dependency)
    path = Path(__file__).resolve().parents[1] / "example/rbm_digits/rbm_digits.py"
    spec = importlib.util.spec_from_file_location("rbm_digits", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sampler = sequence_sampler(short)
    monkeypatch.setattr(module, "SimulatedAnnealingOptimizer", lambda **_: sampler)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    shown = []
    monkeypatch.setattr(module.plt, "imshow", lambda image: shown.append(image.copy()))
    panels = []

    def record_plot():
        panels.append(len(module.plt.gcf().axes))
        module.plt.close()

    monkeypatch.setattr(module.plt, "show", record_plot)
    runner = module.RBMRunner(
        n_components=1, n_iter=1, batch_size=1, learning_rate=0.1, verbose=True, plot_img=True
    )
    with torch.random.fork_rng(devices=[]), module.plt.rc_context():
        runner.fit(np.full((2, width), 0.5, dtype=np.float32))

    # A single-row draw has first bit 1. Step 2 shrinks the bias, then adds -0.05.
    initial = -0.05 if short == 1 else 0.0
    assert runner.rbm.linear_bias[0].item() == pytest.approx(0.99 * initial - 0.05)
    assert len(sampler.draws) == 2
    if short or width == 15:
        assert not shown
        assert panels == [2]
    else:
        assert panels == [1, 2]
        side = {64: 8, 16: 4}[width]
        assert shown[0].shape == (side, 20 * side)
        np.testing.assert_array_equal(shown[0][0, ::side], [1] * 10 + [0] * 10)
