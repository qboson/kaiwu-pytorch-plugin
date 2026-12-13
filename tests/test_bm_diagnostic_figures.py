"""A noninteractive display should not retain a figure every ten steps."""

import importlib.util
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch


@pytest.mark.parametrize("fail", [False, True])
def test_diagnostic_figure_lifetime(monkeypatch, tmp_path, fail):
    plt = pytest.importorskip("matplotlib.pyplot")
    path = Path(__file__).resolve().parents[1] / "example/bm_generation/trainer.py"
    spec = importlib.util.spec_from_file_location("bm_trainer", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    trainer = module.Trainer([torch.ones(1, 2)], Mock(), None, 2, 1, 1)
    pool = Mock()
    pool.map.return_value = [(torch.ones(1, 3), torch.zeros(1, 3))]
    monkeypatch.setattr(module.mp, "Pool", lambda **kwargs: pool)
    monkeypatch.setattr(trainer.bm_net, "sample", lambda worker: torch.zeros(1, 3))

    original = set(plt.get_fignums())
    caller = plt.figure()
    panels = []

    def show():
        panels.append([ax.get_title() for ax in plt.gcf().axes])
        if fail:
            raise RuntimeError("display unavailable")

    monkeypatch.setattr(plt, "show", show)
    try:
        if fail:
            with pytest.raises(RuntimeError, match="display unavailable"):
                trainer.train(10, tmp_path)
        else:
            trainer.train(20, tmp_path)
        assert panels == [["Weights", "Gradients"]] * (1 if fail else 2)
        assert set(plt.get_fignums()) == original | {caller.number}
    finally:
        for number in set(plt.get_fignums()) - original:
            plt.close(number)
