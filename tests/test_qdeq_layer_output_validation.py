"""Regression tests for QDEQ layer output type and shape validation."""

import pytest
import torch
from torch import nn

from kaiwu.torch_plugin.quantum_ai.qdeq import QDEQ, QDEQConfig


class _BroadcastShapeLayer(nn.Module):
    def forward(self, z, x):
        del x
        return z[:, :1]


class _TupleLayer(nn.Module):
    def forward(self, z, x):
        del x
        return (z, None)


def test_qdeq_rejects_mismatched_broadcastable_output_shape():
    """Layer returning [B, 1] for state [B, 3] must raise ValueError."""
    qdeq = QDEQ(_BroadcastShapeLayer(), sampler=object(), config=QDEQConfig(f_thres=3))
    with pytest.raises(ValueError, match="must match state shape"):
        qdeq(torch.randn(2, 3))


def test_qdeq_rejects_non_tensor_layer_output():
    """Layer returning a tuple instead of a Tensor must raise ValueError."""
    qdeq = QDEQ(_TupleLayer(), sampler=object(), config=QDEQConfig(f_thres=3))
    with pytest.raises(ValueError, match="must return a torch.Tensor"):
        qdeq(torch.randn(2, 3))
