"""Solver trial points are not extra training minibatches."""
from copy import deepcopy

import pytest
import torch
from torch import nn

from kaiwu.torch_plugin import QDEQ


class Layer(nn.Module):
    def __init__(self, norm):
        super().__init__()
        self.norm = norm
        self.frozen = nn.BatchNorm1d(2).eval()
        self.untracked = nn.BatchNorm1d(2, track_running_stats=False)

    def forward(self, z, x):
        return self.norm(x + z)


class TrialSolver(QDEQ):
    fail = False

    def solve_fixed_point(self, func, z0):
        for shift in (-40., 100., 0.):
            current = func(z0 + shift)
        if self.fail:
            raise RuntimeError("trial failed")
        self.trial = current
        return z0, {"nstep": 3}


@pytest.mark.parametrize("norm, shape", [
    (nn.BatchNorm1d, (5, 2)), (nn.BatchNorm2d, (3, 2, 4, 2)),
    (nn.BatchNorm3d, (2, 2, 3, 4, 2)),
])
def test_only_reattachment_advances_stats(norm, shape):
    model = TrialSolver(Layer(norm(2, momentum=None)), None)
    reference = deepcopy(model.layer.norm)
    x = torch.arange(torch.Size(shape).numel(), dtype=torch.float32).reshape(shape)
    expected = reference(x)
    actual = model(x)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(model.trial, expected)
    assert model.layer.norm.num_batches_tracked.item() == 1
    torch.testing.assert_close(model.layer.norm.running_mean, reference.running_mean)
    torch.testing.assert_close(model.layer.norm.running_var, reference.running_var)
    assert not model.layer.frozen.training and model.layer.frozen.track_running_stats
    assert not model.layer.untracked.track_running_stats


def test_failed_probe_does_not_record_a_batch():
    model = TrialSolver(Layer(nn.BatchNorm1d(2)), None)
    model.fail = True
    with pytest.raises(RuntimeError, match="trial failed"):
        model(torch.ones(3, 2))
    assert model.layer.norm.track_running_stats
    assert model.layer.norm.num_batches_tracked.item() == 0
    model.fail = False
    model.eval()
    model(torch.ones(3, 2))
    assert model.layer.norm.num_batches_tracked.item() == 0
