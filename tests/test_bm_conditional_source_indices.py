"""A conditional solver pool can have different sizes for different inputs."""

import numpy as np
import torch

from kaiwu.torch_plugin import BoltzmannMachine


def test_conditional_sampling_reports_the_source_of_each_sample():
    class UnevenSampler:
        def __init__(self):
            self.counts = iter((2, 1, 3))

        def solve(self, matrix):
            count = next(self.counts)
            return np.ones((count, len(matrix)))

    model = BoltzmannMachine(4, device="cpu")
    inputs = torch.tensor([[0., 0.], [0., 1.], [1., 0.]])
    samples, indices = model.condition_sample(UnevenSampler(), inputs, return_source_indices=True)
    assert indices.dtype == torch.long
    assert indices.device == samples.device
    torch.testing.assert_close(indices, torch.tensor([0, 0, 1, 2, 2, 2]))
    torch.testing.assert_close(samples[:, :2], inputs[indices])
    torch.testing.assert_close(model.condition_sample(UnevenSampler(), inputs), samples)
