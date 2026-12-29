"""Jacobian penalties should not outlive their forward on the module."""

import gc
import weakref

import pytest
import torch

from kaiwu.torch_plugin import QDEQ, QDEQConfig


class Affine(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(0.25))

    def forward(self, z, x):
        return self.scale * z + x


class Probe(QDEQ):
    fail = False
    previous = None

    def solve_fixed_point(self, func, z0):
        if self.fail:
            self.at_entry = (self.last_jac_loss is None, self.get_last_stats())
            raise RuntimeError("no solution")
        if self.previous is not None:
            gc.collect()
            self.released = self.previous() is None
        return func(z0), {"nstep": 1}


def test_failed_solve_does_not_report_previous_batch():
    model = Probe(Affine(), None, QDEQConfig(jac_loss_vecs=1))
    x = torch.ones(2, 3)
    model(x)
    penalty = model.last_jac_loss
    assert penalty.requires_grad
    model.fail = True
    with pytest.raises(RuntimeError, match="no solution"):
        model(x)
    assert model.at_entry == (True, {})
    assert model.last_jac_loss is None
    assert model.get_last_stats() == {}
    penalty.backward()
    assert torch.isfinite(model.layer.scale.grad)
    model.fail = False
    model(x)
    assert model.get_last_stats() == {"forward_nstep": 1}
    assert model.last_jac_loss is not None


def test_unreferenced_penalty_released_before_new_solve():
    model = Probe(Affine(), None, QDEQConfig(jac_loss_vecs=1))
    x = torch.ones(2, 3)
    model(x)
    model.previous = weakref.ref(model.last_jac_loss)
    model(x)
    assert model.released
