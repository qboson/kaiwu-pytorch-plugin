"""Compare recorded work with calls that actually reached the fixed point map."""
from importlib import import_module

import numpy as np
import pytest
import torch


class Constant(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, z, x):
        self.calls += 1
        return x


@pytest.mark.parametrize("start,steps,expected_best,calls", [
    (1.0, [], 0, 1),
    (0.0, [None], 0, 4),
    (0.0, [0.75, 2.0], 1, 9),
])
def test_step_cost_and_best_iterate(monkeypatch, start, steps, expected_best, calls):
    mod = import_module("kaiwu.torch_plugin.quantum_ai.qdeq")
    coefficients = iter(steps)

    def choose(*args):
        step = next(coefficients)
        return None if step is None else np.array([step, 0., 0.])

    monkeypatch.setattr(mod, "_sample_coefficients", choose)
    monkeypatch.setattr(mod, "_search_directions",
                        lambda r, *args: torch.ones((3, *r.shape)))
    layer = Constant()
    deq = mod.QDEQ(layer, object(), mod.QDEQConfig(f_thres=2, num_basis=3))
    x = torch.ones(1, 1)
    chosen, _ = deq.solve_fixed_point(lambda z: layer(z, x), torch.full_like(x, start))
    assert chosen.item() == (0.75 if expected_best else start)
    assert layer.calls == calls
    coefficients = iter(steps)
    layer.calls = 0
    deq.eval()(x, torch.full_like(x, start))
    stats = deq.get_last_stats()
    assert stats["forward_nfe"] == layer.calls - 1 == calls
    assert stats["forward_best_step"] == expected_best
    assert stats["forward_nstep"] == sum(step is not None for step in steps)
