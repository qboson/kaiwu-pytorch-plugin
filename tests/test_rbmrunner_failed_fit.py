"""Sampler failures must not publish a partially trained RBM."""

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


@pytest.mark.parametrize("refit", [False, True])
def test_second_batch_failure(refit):
    entry = load_example("rbm_digits/rbm_digits.py")
    runner = entry.RBMRunner(n_components=2, n_iter=1, batch_size=2)
    runner.device = torch.device("cpu")
    x = np.ones((4, 3), dtype=np.float32)

    class Sampler:
        calls = 0
        fail = False

        def solve(self, matrix):
            self.calls += 1
            if self.fail and self.calls == 2:
                raise RuntimeError("sampler unavailable")
            return np.ones((2, len(matrix)))

    runner.sampler = Sampler()
    if refit:
        runner.fit(x)
        before = runner.transform(x)
    previous = runner.rbm
    runner.sampler.calls = 0
    runner.sampler.fail = True
    with pytest.raises(RuntimeError, match="sampler unavailable"):
        runner.fit(np.ones((4, 5), dtype=np.float32))
    assert runner.rbm is previous
    if refit:
        np.testing.assert_array_equal(runner.transform(x), before)
    else:
        with pytest.raises(ValueError, match="not trained"):
            runner.transform(x)
