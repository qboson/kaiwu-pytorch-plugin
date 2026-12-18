"""The ETTh1 baseline and implicit backward share one bounded Anderson solve."""

from dataclasses import replace
import importlib.util
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch


def example():
    path = Path(__file__).resolve().parents[1] / "example/qdeq/simple/etth1_common.py"
    spec = importlib.util.spec_from_file_location("etth1_common", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("stop", ["abs", "rel"])
@pytest.mark.parametrize("history", [2, 128])
def test_forward_delegates_with_its_own_budget(monkeypatch, history, stop):
    # Other suites reload the plugin during collection. Resolve the module
    # together with the example so the spy observes the same solver.
    from kaiwu.torch_plugin.quantum_ai import qdeq

    cfg = qdeq.QDEQConfig(f_thres=5, f_eps=1e-12, b_thres=9, b_eps=0.1,
                           anderson_m=history, stop_mode=stop)
    baseline = example().AndersonDEQ(torch.nn.Identity(), cfg)
    initial = torch.zeros(2, 2, 3, dtype=torch.float64)

    def contract(z):
        return z * 0.35 + torch.arange(3, dtype=z.dtype)

    reference = replace(cfg, anderson_m=min(history, cfg.f_thres))
    expected, stats = qdeq._anderson_solver(contract, initial, reference, 5, cfg.f_eps)
    shared = Mock(wraps=qdeq._anderson_solver)
    monkeypatch.setattr(qdeq, "_anderson_solver", shared)
    actual, observed = baseline.solve_fixed_point(contract, initial)
    shared.assert_called_once()
    assert shared.call_args.args[-2:] == (cfg.f_thres, cfg.f_eps)
    torch.testing.assert_close(actual, expected)
    assert observed == pytest.approx(stats)


def test_short_solve_does_not_allocate_unused_history(monkeypatch):
    from kaiwu.torch_plugin.quantum_ai import qdeq

    initial = torch.zeros(2, 3)
    allocate = Mock(wraps=torch.zeros)
    monkeypatch.setattr(torch, "zeros", allocate)
    cfg = qdeq.QDEQConfig(anderson_m=128)
    qdeq._anderson_solver(lambda z: 0.4 * z + 1, initial, cfg, 5, 1e-6)
    assert (2, 6, 6) in [call.args for call in allocate.call_args_list]
    assert all(128 not in call.args and 129 not in call.args for call in allocate.call_args_list)
