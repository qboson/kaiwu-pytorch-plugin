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


def test_adjacent_sensor_levels_preserve_variation_and_ot_gradient(forecaster):
    """A one-ulp offset must not move an unchanged sensor's prediction."""
    step = 2.0**-20
    seen = []
    handle = forecaster.embed.register_forward_pre_hook(lambda _, args: seen.append(args[0]))
    results = []
    for level in (8.0, 8.0 + step):
        history = _history(level)
        history[:, 1::2, :-1] += step
        prediction = forecaster(history)[:, :, -1]
        loss = torch.nn.functional.mse_loss(prediction, history[:, :, -1])
        gradient, = torch.autograd.grad(loss, forecaster.embed.weight)
        results.append((prediction.detach(), gradient))
    handle.remove()

    # The exact mean lies halfway between the two observed values.
    half_step = step / 2
    scale = half_step * (96 / 95) ** 0.5 + 1e-5
    expected = _history(0.0)[:, :, -1] * (half_step / scale)
    for tokens in seen:
        torch.testing.assert_close(tokens[:, 0], expected)
    torch.testing.assert_close(results[0], results[1], rtol=0, atol=0)


def test_small_forecast_correction_survives_rescaling(forecaster):
    """Add a small positive prediction before rounding a midpoint to FP32."""
    step = 2.0**-20
    history = _history(8.0)
    history[:, 1::2, :-1] += step
    with torch.no_grad():
        forecaster.head.weight.zero_()
        forecaster.head.bias.fill_(0.01)
        actual = forecaster(history)[:, :, :-1]
    # A 0.01 prediction moves the midpoint by less than half a step.
    torch.testing.assert_close(actual, torch.full_like(actual, 8.0 + step), rtol=0, atol=0)


def test_large_constant_window_needs_no_sum(forecaster):
    """Every reading is finite, although adding the 96 values overflows FP32."""
    level = 2.0**124
    with torch.no_grad():
        reference = forecaster(_history(0.0))
        shifted = forecaster(_history(level))
    assert torch.isfinite(shifted).all()
    torch.testing.assert_close(shifted[:, :, -1], reference[:, :, -1], rtol=0, atol=0)
