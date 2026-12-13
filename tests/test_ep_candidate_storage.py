"""Selecting one EP row should not keep all preceding candidate pools alive."""

import weakref

import numpy as np
import torch

from kaiwu.torch_plugin import EquilibriumPropagation


def test_batch_releases_discarded_spins(monkeypatch):
    model = EquilibriumPropagation(layer_sizes=[1, 2])
    with torch.no_grad():
        model.layers[0].weight.zero_()
        model.layers[0].bias.copy_(torch.tensor([1.0, -1.0]))

    pools = []
    live = []
    einsum = np.einsum

    def track_pool(subscripts, *args, **kwargs):
        if subscripts == "bi,ij,bj->b":
            pools.append(weakref.ref(args[0]))
        return einsum(subscripts, *args, **kwargs)

    class Sampler:
        def solve(self, matrix):
            live.append(sum(ref() is not None for ref in pools))
            candidates = np.ones((64, 3))
            candidates[-1] = [-1, 1, -1]
            return candidates

    monkeypatch.setattr(np, "einsum", track_pool)
    states, = model.equilibrate(torch.zeros(8, 1), Sampler())
    torch.testing.assert_close(states, torch.tensor([[1.0, -1.0]]).expand(8, 2))
    assert len(pools) == 8
    # The loop can still hold the immediately preceding pool while solving.
    assert max(live) <= 1
