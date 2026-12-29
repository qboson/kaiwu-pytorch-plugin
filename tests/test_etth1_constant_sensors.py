"""Window centering in the ETTh1 forecaster, independent of CSV preprocessing."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest
import torch


@pytest.fixture(name="forecaster")
def _make_forecaster():
    """Use the real attention block and the deterministic CPU Anderson baseline."""
    pytest.importorskip("pandas")
    path = Path(__file__).resolve().parents[1] / "example/qdeq/simple/etth1_common.py"
    spec = spec_from_file_location("etth1_common", path)
    common = module_from_spec(spec)
    spec.loader.exec_module(common)
    config = common.build_config()
    config.f_thres = config.b_thres = 3
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        return common.DEQForecaster(96, 96, None, config, d_model=8, n_heads=2, d_ff=16)


def _history(level):
    history = torch.full((2, 96, 7), level, dtype=torch.float32)
    history[:, :, -1] = 2 * (torch.arange(96) % 2) - 1
    return history


def test_constant_sensors_do_not_change_the_other_forecast(forecaster):
    """All constant sensors become zero tokens before the embedding."""
    forecaster.eval()
    seen = []
    handle = forecaster.embed.register_forward_pre_hook(lambda _, args: seen.append(args[0]))
    with torch.no_grad():
        reference = forecaster(_history(0.0))
        shifted = forecaster(_history(5.1))
    handle.remove()
    torch.testing.assert_close(shifted[:, :, -1], reference[:, :, -1], rtol=0, atol=0)
    assert torch.count_nonzero(seen[1][:, :-1]) == 0
    # The varying sensor still uses sample standard deviation and the same floor.
    expected = _history(0.0)[:, :, -1] / ((96 / 95) ** 0.5 + 1e-5)
    torch.testing.assert_close(seen[1][:, -1], expected)
    torch.testing.assert_close(shifted[:, :, :-1], reference[:, :, :-1] + 5.1)


def test_constant_sensor_levels_do_not_change_ot_training(forecaster):
    """The loss uses only the last sensor, whose history and target are unchanged."""
    target = _history(0.0)[:, :, -1]
    gradients = []
    for level in (0.0, 2.2):
        output = forecaster(_history(level))[:, :, -1]
        loss = torch.nn.functional.mse_loss(output, target)
        gradients.append(torch.autograd.grad(loss, forecaster.embed.weight)[0])
    assert gradients[0].norm() > 0
    torch.testing.assert_close(gradients[1], gradients[0], rtol=0, atol=0)
