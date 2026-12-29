"""The Anderson baseline must not use later windows to score earlier ones."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest
import torch


@pytest.fixture(name="common", scope="module")
def _load_example():
    pytest.importorskip("pandas")
    path = Path(__file__).resolve().parents[1] / "example/qdeq/simple/etth1_common.py"
    spec = spec_from_file_location("etth1_common", path)
    example = module_from_spec(spec)
    spec.loader.exec_module(example)
    return example


@torch.no_grad()
def test_future_readings_do_not_change_the_first_forecast(common):
    """Change only readings after both the first history and its 96 targets."""
    time = torch.arange(440).float()[:, None]
    phase = torch.arange(7).float()[None, :]
    values = torch.sin(time / (3 + phase)) + torch.cos((time + phase) / 11)
    stopped = values.clone()
    stopped[192:] = 0
    original, modified = [
        common.ETTh1Windows(data.numpy(), 96, 96, stride=8) for data in (values, stopped)
    ]
    torch.testing.assert_close(original[0], modified[0])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(4)
        model = common.DEQForecaster(96, 96, None, common.build_config()).eval()
    before = model(torch.stack([history for history, _ in original]))
    after = model(torch.stack([history for history, _ in modified]))
    # The first 13 histories end before the first changed observation.
    torch.testing.assert_close(before[:13], after[:13])


@pytest.mark.parametrize("mode", ["abs", "rel"])
def test_converged_window_does_not_enter_a_singular_solve(common, mode):
    """One row needs one mixing step. The other needs two independent directions."""
    cfg = common.build_config()
    cfg.stop_mode = mode
    cfg.anderson_lam = 0.0
    solver = common.AndersonDEQ(torch.nn.Identity(), cfg).eval()
    bias = torch.tensor([[1.0, 0.0], [1.0, 1.0]], dtype=torch.float64)
    slope = torch.tensor([0.5, 0.25], dtype=torch.float64)
    solution, stats = solver.solve_fixed_point(lambda z: z * slope + bias, torch.zeros_like(bias))
    torch.testing.assert_close(solution, bias / (1 - slope))
    assert stats["nstep"] == 2
    assert stats["residual"] < 1e-10


def test_slow_window_cannot_extend_a_converged_solve(common):
    """Even a later improvement must not replace a result already within tolerance."""
    cfg = common.build_config()
    cfg.f_eps = 0.1
    solver = common.AndersonDEQ(torch.nn.Identity(), cfg).eval()

    def solve(bias):
        start = torch.zeros_like(bias)
        return solver.solve_fixed_point(lambda z: 0.9 * torch.tanh(z) + bias, start)

    offsets = torch.tensor([[0.1], [0.5]], dtype=torch.float64)
    first, fast = solve(offsets[:1])
    second, slow = solve(offsets[1:])
    assert fast["nstep"] < slow["nstep"]
    both, stats = solve(offsets)
    torch.testing.assert_close(both, torch.cat((first, second)))
    assert stats["nstep"] == slow["nstep"]
    assert stats["residual"] == pytest.approx(max(fast["residual"], slow["residual"]))
