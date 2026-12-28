"""Check the BM generation example against exact likelihood gradients on tiny graphs."""

import importlib
from itertools import product
from pathlib import Path
import sys
from unittest.mock import Mock

import numpy as np
import pytest
import torch


@pytest.fixture
def example(monkeypatch):
    """Keep the example's unqualified trainer module local to each test."""
    folder = Path(__file__).resolve().parents[1] / "example" / "bm_generation"
    monkeypatch.syspath_prepend(str(folder))
    previous = sys.modules.pop("trainer", None)
    try:
        with torch.random.fork_rng(devices=[]):
            yield importlib.import_module("trainer")
    finally:
        sys.modules.pop("trainer", None)
        if previous is not None:
            sys.modules["trainer"] = previous


class UniformSampler:
    """Enumerate every free spin assignment, exact at zero model parameters."""

    def __init__(self):
        self.sizes = []

    def solve(self, matrix):
        self.sizes.append(len(matrix))
        spins = list(product((-1.0, 1.0), repeat=len(matrix) - 1))
        return np.column_stack((spins, np.ones(len(spins))))


def exact_likelihood_losses(quadratic, linear, observations, num_output):
    """Independently sum elementary energies over observed/input/latent assignments."""
    states = torch.tensor(list(product((0.0, 1.0), repeat=len(linear))))
    energy = -(states * linear).sum(dim=1)
    for first in range(len(linear)):
        for second in range(first + 1, len(linear)):
            energy = energy - quadratic[first, second] * states[:, first] * states[:, second]
    joint_losses, conditional_losses = [], []
    num_visible = observations.shape[1]
    num_input = num_visible - num_output
    for observation in observations:
        data_matches = (states[:, :num_visible] == observation).all(dim=1)
        input_matches = (states[:, :num_input] == observation[:num_input]).all(dim=1)
        observed_log_partition = torch.logsumexp(-energy[data_matches], 0)
        joint_losses.append(torch.logsumexp(-energy, 0) - observed_log_partition)
        conditional_losses.append(
            torch.logsumexp(-energy[input_matches], 0) - observed_log_partition
        )
    return torch.stack(joint_losses).mean(), torch.stack(conditional_losses).mean()


@pytest.mark.parametrize("num_hidden", [0, 1])
@pytest.mark.parametrize("alpha", [0.0, 0.35, 1.0])
@pytest.mark.parametrize("num_output", [0, 1])
def test_conditional_gradient(example, monkeypatch, tmp_path, num_hidden, alpha, num_output):
    """Compare every bias and coupling gradient, including a hidden unit after the output."""
    # Exercise a real two-worker pool once. Run the other combinations in
    # process to check the solver calls without paying for repeated spawns.
    spawn = (num_hidden, alpha, num_output) == (1, 0.35, 1)
    if spawn:
        monkeypatch.setattr(example.mp, "Pool", example.mp.get_context("spawn").Pool)
    else:
        pool = Mock()
        pool.map.side_effect = lambda fn, chunks: list(map(fn, chunks))
        monkeypatch.setattr(example.mp, "Pool", Mock(return_value=pool))
        monkeypatch.setattr(example.kw.common, "set_log_level", Mock())

    observations = torch.tensor([[1.0, 1.0], [0.0, 1.0]])
    sampler = UniformSampler()
    saver = Mock()
    trainer = example.Trainer(
        [observations], saver, sampler, num_visible=2, num_hidden=num_hidden, num_output=num_output
    )
    model = trainer.bm_net
    with torch.no_grad():
        model.quadratic_coef.zero_()
        model.linear_bias.zero_()
    trainer.set_cost_parameter(alpha=alpha, beta=1.0)
    joint, conditional = exact_likelihood_losses(
        model.quadratic_coef, model.linear_bias, observations, num_output
    )
    expected_w, expected_b = torch.autograd.grad(
        alpha * joint + (1 - alpha) * conditional, (model.quadratic_coef, model.linear_bias)
    )

    trainer.train(max_steps=1, save_path=str(tmp_path), num_processes=2)

    torch.testing.assert_close(model.quadratic_coef.grad, expected_w)
    torch.testing.assert_close(model.linear_bias.grad, expected_b)
    if not num_output:
        # One free sample and one clamped sample per input, no second solve.
        assert sampler.sizes == [3 + num_hidden, 1 + num_hidden, 1 + num_hidden]
        assert saver.output_loss.call_args.args[2] == 0.0
