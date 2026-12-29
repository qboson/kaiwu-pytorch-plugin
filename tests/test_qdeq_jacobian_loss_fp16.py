"""Regression tests for FP16/BF16 overflow avoidance in QDEQ.jacobian_loss."""

import pytest
import torch

from kaiwu.torch_plugin.quantum_ai.qdeq import QDEQ


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_jacobian_loss_low_precision_large_state_stays_finite(dtype):
    """Large FP16/BF16 state must not overflow intermediate squared norm to inf."""
    torch.manual_seed(0)
    z_star = torch.randn((8, 128, 128), dtype=dtype, requires_grad=True)
    new_z = 2.0 * z_star

    loss = QDEQ.jacobian_loss(new_z, z_star, vecs=2)
    assert torch.isfinite(loss)
    assert loss.item() > 0.0
