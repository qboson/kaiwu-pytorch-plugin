import numpy as np
import pytest
import torch

from kaiwu.torch_plugin import EquilibriumPropagation


@pytest.mark.parametrize("counts", [(1, 2, 1, 2, 1), (2, 2, 2, 2, 2)])
def test_reused_solver_buffer_preserves_every_batch_rows_candidates(counts):
    class BufferedSampler:
        def __init__(self):
            self.results = np.empty((2, 2), dtype=np.int8)
            self.step = 0

        def solve(self, _matrix):
            count = counts[self.step]
            spin = expected[self.step]
            self.step += 1
            self.results[:] = [-spin, -1]
            return self.results[:count]

    expected = [-1, -1, 1, -1, 1]
    model = EquilibriumPropagation(layer_sizes=[1, 1])
    with torch.no_grad():
        model.layers[0].weight.fill_(1)
        model.layers[0].bias.zero_()
    states, = model.equilibrate(torch.ones(5, 1), BufferedSampler())
    assert states.flatten().tolist() == expected
