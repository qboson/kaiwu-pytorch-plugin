"""Check per-observation weighting in the BM example with synthetic binary states."""

from copy import deepcopy
from dataclasses import dataclass
from importlib import import_module
from multiprocessing.pool import ThreadPool
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import torch


@dataclass
class PoolSampler:
    """Use the last hidden field to vary pool size with the first visible bit."""

    uniform: bool = False
    empty_width: int | None = None

    def solve(self, matrix):
        """Return deterministic spin rows for each conditioning width."""
        width = len(matrix)
        if width == 5:
            return np.array([[-1, -1, -1, -1, 1], [1, -1, -1, -1, 1]])
        first = matrix[-2, -1] > 0
        rows = 1
        if not self.uniform:
            if width == 3 and not first:
                rows = 3
            elif width == 4 and first:
                rows = 2
        if width == self.empty_width and not first:
            return np.empty((0, width))
        spins = np.ones((rows, width))
        for i in range(1, rows):
            spins[i, i - 1] = -1
        return spins


@pytest.fixture(name="trainer_module")
def load_trainer(monkeypatch):
    """Keep the example importable in spawned workers and run on CPU."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    trainer = import_module("example.bm_generation.trainer")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(trainer.mp, "Pool", ThreadPool)
    return trainer


def make_trainer(module, sampler):
    """Use three inputs so the two worker chunks also have different lengths."""
    batch = torch.tensor([[0., 1.], [1., 0.], [1., 1.]])
    trainer = module.Trainer([batch], Mock(), sampler, num_visible=2, num_hidden=2, num_output=1)
    with torch.no_grad():
        trainer.bm_net.quadratic_coef.zero_()
        trainer.bm_net.quadratic_coef[0, 3] = 1
        trainer.bm_net.linear_bias.copy_(torch.tensor([1., 2., 3., 0.]))
    return trainer


@pytest.mark.parametrize("uniform,workers", [(True, 1), (False, 1), (False, 2)])
def test_training_matches_per_input_energy(trainer_module, monkeypatch, uniform, workers):
    """Compare both loss terms, parameter gradients and a real Adam update."""
    if workers == 2:
        monkeypatch.setattr(trainer_module.mp, "Pool", trainer_module.mp.get_context("spawn").Pool)
    trainer = make_trainer(trainer_module, PoolSampler(uniform))
    reference = deepcopy(trainer.bm_net)
    optimizer = torch.optim.Adam(reference.parameters(), lr=0.001)
    positive = [
        [[0, 1, 1, 1], [0, 1, 0, 1], [0, 1, 1, 0]],
        [[1, 0, 1, 1]],
        [[1, 1, 1, 1]],
    ]
    conditional = [
        [[0, 1, 1, 1]],
        [[1, 1, 1, 1], [1, 0, 1, 1]],
        [[1, 1, 1, 1], [1, 0, 1, 1]],
    ]

    def average(groups, mask=False):
        means = []
        for group in groups:
            states = torch.tensor(group[:1] if uniform else group, dtype=torch.float32)
            if mask:
                states[:, -1] = 0
            means.append(reference(states).mean())
        return sum(means) / len(means)

    negative = reference(torch.tensor([[0., 0., 0., 0.], [1., 0., 0., 0.]])).mean()
    kl = average(positive) - negative
    ncl = average(positive, True) - average(conditional, True)
    loss = (kl + ncl) / 2
    loss.backward()
    optimizer.step()

    trainer.train(1, None, num_processes=workers)
    actual = trainer.saver.output_loss.call_args.args
    assert actual == pytest.approx((1, kl.item(), ncl.item(), loss.item()), abs=1e-6)
    for learned, expected in zip(trainer.bm_net.parameters(), reference.parameters()):
        torch.testing.assert_close(learned.grad, expected.grad)
        torch.testing.assert_close(learned, expected)


@pytest.mark.parametrize("empty_width", [3, 4])
def test_missing_conditional_pool_rejects_batch(trainer_module, empty_width):
    """Do not silently drop a row from either conditional phase."""
    trainer = make_trainer(trainer_module, PoolSampler(empty_width=empty_width))
    before = deepcopy(trainer.bm_net.state_dict())
    with pytest.raises(ValueError, match="conditional"):
        trainer.train(1, None)
    torch.testing.assert_close(trainer.bm_net.state_dict(), before)
    trainer.saver.output_loss.assert_not_called()
