"""A search direction should not carry storage for all other probes."""
from importlib import import_module

import numpy as np
import pytest
import torch


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_shift_workspace_and_numerics(monkeypatch, dtype):
    qdeq = import_module("kaiwu.torch_plugin.quantum_ai.qdeq")
    z = torch.linspace(-1, 1, 60, dtype=dtype).reshape(3, 4, 5).transpose(1, 2)
    cfg = qdeq.QDEQConfig(num_basis=6, fd_eps=0.002)
    basis = torch.arange(cfg.num_basis * z.numel(), dtype=dtype).reshape(6, *z.shape) / 120
    observed = []
    storage = []

    def layer(x):
        storage.append(x.untyped_storage().nbytes())
        return x.sin() * 0.3 + 0.2

    def select(g, *args):
        observed.append(g.clone())
        return np.zeros(cfg.num_basis)

    monkeypatch.setattr(qdeq, "_search_directions", lambda *args: basis)
    monkeypatch.setattr(qdeq, "_sample_coefficients", select)
    with torch.no_grad():
        qdeq._ising_fixed_point_solver(layer, z, None, cfg, 1, 1e-8)
    assert len(observed) == 1
    assert len(storage) == cfg.num_basis + 2
    probe_sizes = storage[1:-1]
    residual = layer(z) - z
    shifted = z + cfg.fd_eps * basis
    reference = torch.stack([(layer(x) - x - residual).reshape(-1) for x in shifted])
    torch.testing.assert_close(observed[0], (reference / cfg.fd_eps).double(), rtol=0, atol=0)
    assert max(probe_sizes) <= z.numel() * z.element_size()
