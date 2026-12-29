"""Numerical checks for the identity term of the QDEQ residual Jacobian."""

from dataclasses import dataclass
from itertools import product

import numpy as np
import pytest
import torch

from kaiwu.torch_plugin import QDEQ, QDEQConfig


@dataclass
class TinySampler:
    """Exhaustively maximize each three-spin problem with deterministic ties."""

    calls: int = 0

    def solve(self, matrix):
        """Return only the maximizing row, as a one-solution sampler would."""
        self.calls += 1
        assert matrix.shape == (3, 3)
        spins = np.array(list(product((1.0, -1.0), repeat=3)))
        values = np.einsum("bi,ij,bj->b", spins, matrix, spins)
        return spins[[values.argmax()]]


class SaturatingLayer(torch.nn.Module):
    """For x > 0 the unique fixed point lies on the upper plateau at 1.25x."""

    def forward(self, z, x):
        """The initial negative probe has exactly the same image as zero."""
        return x + 0.5 * torch.minimum(z.relu(), 0.5 * x)


@pytest.mark.parametrize("dtype,scale", [
    (torch.bfloat16, 1.0),
    (torch.float16, 8.0),
    (torch.float32, 32768.0),
    (torch.float64, 32768.0),
])
def test_flat_probe_preserves_residual_direction(dtype, scale):
    """A locally constant layer still has a nonzero residual derivative."""
    sampler = TinySampler()
    config = QDEQConfig(num_basis=1, coeff_bits=2, coeff_range=1.0, f_thres=2)
    model = QDEQ(SaturatingLayer(), sampler, config)
    x = torch.tensor([[scale]], dtype=dtype)
    with torch.no_grad():
        output = model(x)
    torch.testing.assert_close(output, 1.25 * x)
    assert model.get_last_stats()["forward_residual"] < config.f_eps
    assert sampler.calls == 2


def test_nonconstant_probe_with_reused_layer_output():
    """The layer derivative must contribute even when probes reuse storage."""
    x = torch.ones(1, 1, dtype=torch.float64)
    buffer = torch.empty_like(x)
    calls = []

    def affine(z, inputs):
        calls.append(z.item())
        return buffer.copy_(0.5 * z + inputs)

    sampler = TinySampler()
    config = QDEQConfig(num_basis=1, coeff_bits=2, coeff_range=2.0, f_thres=1)
    model = QDEQ(affine, sampler, config)
    with torch.no_grad():
        output = model(x)
    # z = 0.5 z + 1 requires a full step of 2, not the identity-only step.
    torch.testing.assert_close(output, 2 * x)
    assert model.get_last_stats()["forward_residual"] < config.f_eps
    assert sampler.calls == 1
    assert len(calls) == 4  # Initial, shifted, updated and final layer calls.
