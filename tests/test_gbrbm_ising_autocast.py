"""Check that CPU autocast preserves the GBRBM solver's Ising objective."""

import numpy as np
import torch

from kaiwu.torch_plugin.bm.gbrbm import GaussianBernoulliRestrictedBoltzmannMachine


class TwoStateSolver:
    """Exhaustively maximize the Ising score of one bit plus the gauge spin."""

    def solve(self, matrix):
        """Return the best state as a single solver row."""
        states = np.array([[-1, 1], [1, 1]])
        scores = np.einsum("bi,ij,bj->b", states, matrix, states)
        return states[[np.argmax(scores)]]


def test_gbrbm_ising_sampling_preserves_fp32_under_cpu_autocast():
    # Integrating out the Gaussian gives bit 1 a score of W**2/2 + b.
    # It is positive for W=1.001, but negative if BF16 rounds W to 1.
    model = GaussianBernoulliRestrictedBoltzmannMachine(
        num_visible=1,
        num_hidden=1,
        dtype=torch.float32,
        device="cpu",
        quadratic_coef=torch.tensor([[1.001]], dtype=torch.float32),
        linear_bias=torch.tensor([-0.5005], dtype=torch.float32),
    )
    with torch.no_grad():
        model.mu.zero_()
        model.log_var.zero_()

    sampler = TwoStateSolver()
    fp32_sample = model.sample(sampler)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        amp_sample = model.sample(sampler)

    torch.testing.assert_close(fp32_sample[:, 1], torch.ones(1, dtype=torch.float32))
    torch.testing.assert_close(amp_sample[:, 1], fp32_sample[:, 1])
