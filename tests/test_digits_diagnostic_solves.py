"""Plotting a batch must not consume the following batch's sampler output."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch


def load_example(relative):
    pytest.importorskip("seaborn")
    path = Path(__file__).resolve().parents[1] / "example" / relative
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class AlternatingSampler:
    calls = 0

    def solve(self, matrix):
        self.calls += 1
        spins = np.ones((20, len(matrix)))
        if self.calls % 2:
            spins[:, :-1] = -1
        return spins


@pytest.mark.parametrize("kind", ["rbm", "dbn"])
def test_visualization_preserves_sampler_stream(kind, monkeypatch):
    path = "rbm_digits/rbm_digits.py" if kind == "rbm" else "dbn_digits/dbn_trainer.py"
    entry = load_example(path)
    plt = entry.plt
    monkeypatch.setattr(plt, "show", lambda: None)
    rows = np.zeros((4, 64), dtype=np.float32)
    plots = []

    def preview(samples, size):
        plots.append(samples.copy())
        return samples.reshape(20, 8, 8)[0]

    def train(plot):
        torch.random.default_generator.manual_seed(42)
        sampler = AlternatingSampler()
        if kind == "rbm":
            runner = entry.RBMRunner(n_components=2, n_iter=1, batch_size=2,
                                     verbose=True, plot_img=plot)
            runner.sampler = sampler
            runner.device = torch.device("cpu")
            runner.gen_digits_image = preview
            model = runner.fit(rows).rbm
        else:
            trainer = entry.DBNTrainer(n_epochs_rbm=1, batch_size=2, shuffle=False,
                                       verbose=True, plot_img=plot)
            trainer.sampler = sampler
            trainer._gen_digits_image = preview
            trainer._visualize_weights_gradients = lambda *args: None
            trainer._visualize_current_reconstruction = lambda *args: None
            dbn = entry.UnsupervisedDBN([2])
            dbn.device = torch.device("cpu")
            dbn.create_rbm_layer(64)
            trainer.train(dbn, rows)
            model = dbn.get_rbm_layer(0)
        return sampler.calls, model.state_dict()

    before = set(plt.get_fignums())
    try:
        with torch.random.fork_rng(devices=[]):
            calls, reference = train(False)
            plotted_calls, trained = train(True)
        assert calls == plotted_calls == 2
        assert len(plots) == 1 and not plots[0].any()
        torch.testing.assert_close(trained, reference, atol=0, rtol=0)
    finally:
        for number in set(plt.get_fignums()) - before:
            plt.close(number)
