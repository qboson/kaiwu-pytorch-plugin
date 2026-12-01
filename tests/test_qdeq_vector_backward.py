"""Implicit gradients for a QDEQ state that has no batch axis."""

import unittest

import torch
from torch import nn

from kaiwu.torch_plugin.qdeq import QDEQ, QDEQConfig, _anderson_solver


class _CoupledLayer(nn.Module):
    """Linear layer whose Jacobian couples every coordinate."""

    def __init__(self):
        super().__init__()
        generator = torch.Generator().manual_seed(1)
        weight = torch.randn(4, 4, generator=generator, dtype=torch.float64)
        radius = torch.linalg.eigvals(weight).abs().max()
        self.weight = nn.Parameter(weight / (radius + 0.3))

    def forward(self, latent, inputs):
        """Return ``latent @ W^T + inputs``."""
        return latent @ self.weight.T + inputs


class _ExactQDEQ(QDEQ):
    """Replace the Ising search with fixed-point iteration."""

    def solve_fixed_point(self, func, initial):
        """Iterate the layer until the linear fixed point is reached."""
        latent = initial
        for _ in range(80):
            latent = func(latent)
        return latent.detach(), {"nstep": 80.0, "residual": 0.0, "sampler_time": 0.0}


def _vector_model():
    """Build one trainable QDEQ whose backward solve is Anderson mixing."""
    config = QDEQConfig(
        b_thres=25, b_eps=1e-10, stop_mode="abs", anderson_m=5, jac_loss_vecs=0
    )
    return _ExactQDEQ(_CoupledLayer(), None, config).train()


class TestVectorAndersonBackward(unittest.TestCase):
    """A single state vector must be mixed as one sample."""

    def test_vector_solver_matches_the_batched_fixed_point(self):
        """Per-coordinate mixing leaves a coupled linear residual behind."""
        matrix = torch.randn(4, 4, dtype=torch.float64)
        matrix = matrix / (torch.linalg.eigvals(matrix).abs().max() + 0.2)
        bias = torch.randn(4, dtype=torch.float64)
        exact = torch.linalg.solve(torch.eye(4, dtype=torch.float64) - matrix, bias)
        config = QDEQConfig(anderson_m=4, anderson_lam=1e-4, stop_mode="abs")

        def fixed_point(state):
            """Apply one coupled linear update."""
            return matrix @ state + bias

        vector, _ = _anderson_solver(
            fixed_point, torch.zeros(4, dtype=torch.float64), config, 15, 1e-12
        )
        torch.testing.assert_close(vector, exact, atol=1e-3, rtol=1e-3)

    def test_unbatched_gradient_matches_the_batched_state(self):
        """One row with shape ``(D,)`` gets the same implicit gradient as ``(1, D)``."""
        inputs = torch.tensor([0.4, -0.2, 0.7, 0.1], dtype=torch.float64)
        gradients = []
        for state in (inputs, inputs.reshape(1, -1)):
            model = _vector_model()
            output = model(state)
            output.sum().backward()
            gradients.append(model.layer.weight.grad.detach().clone())
        torch.testing.assert_close(gradients[0], gradients[1], atol=1e-8, rtol=1e-8)
