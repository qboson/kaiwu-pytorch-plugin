"""Regression tests for aligning QDEQ forward inputs to layer parameter device."""

import torch
from torch import nn

from kaiwu.torch_plugin.quantum_ai.qdeq import QDEQ, QDEQConfig


class _LinearLayer(nn.Module):
    def __init__(self, dim: int = 3) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim)

    def forward(self, z, x):
        return 0.5 * self.proj(z) + x


class _StubQDEQ(QDEQ):
    def solve_fixed_point(self, func, z0):
        return func(z0), {"nstep": 1.0, "residual": 0.0}


def test_qdeq_forward_aligns_cpu_inputs_to_meta_layer_device():
    """Parent.to('meta') followed by CPU x/z0 must align inputs without device mismatch."""
    parent = nn.Module()
    parent.qdeq = _StubQDEQ(_LinearLayer(3), sampler=object(), config=QDEQConfig())
    parent.to("meta")

    out = parent.qdeq(torch.randn(2, 3), z0=torch.zeros(2, 3))
    assert out.device.type == "meta"
    assert out.shape == (2, 3)
