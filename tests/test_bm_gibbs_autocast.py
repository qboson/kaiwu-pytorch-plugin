"""Check the full BM's Gibbs transition law under CPU autocast."""

import math

import pytest
import torch

from kaiwu.torch_plugin.bm.full_boltzmann_machine import BoltzmannMachine


def make_model(dtype=torch.float32):
    """The field of bit 2 given bits (1, 1) is exactly one in FP32."""
    return BoltzmannMachine(
        3,
        quadratic_coef=torch.tensor(
            [[0, 0, 4097], [0, 0, -4096], [0, 0, 0]], dtype=dtype
        ),
        linear_bias=torch.zeros(3, dtype=dtype),
        device="cpu",
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_gibbs_conditional_matches_binary_energy_gap(dtype):
    """Compare a one-bit transition to the exact two-state distribution."""
    model = make_model()
    visible = torch.ones(8192, 2)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        with torch.autocast("cpu", dtype=dtype):
            samples = model.gibbs_sample(num_steps=1, s_visible=visible)
            assert torch.is_autocast_enabled("cpu")
            assert torch.get_autocast_dtype("cpu") == dtype

    # E(1,1,0) = 0 and E(1,1,1) = -4097 + 4096 = -1.
    expected = math.exp(1) / (1 + math.exp(1))
    assert samples[:, 2].mean().item() == pytest.approx(expected, abs=0.04)
    torch.testing.assert_close(samples[:, :2], visible)
    assert not samples.requires_grad


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("clamped", [False, True])
def test_gibbs_preserves_seeded_chain_and_rng(dtype, clamped):
    """Free and clamped chains should consume the same draws as FP32."""
    model = make_model()
    args = {"s_visible": torch.ones(64, 2)} if clamped else {"num_sample": 64}
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(123)
        expected = model.gibbs_sample(num_steps=4, **args)
        next_draw = torch.rand(8)
        torch.random.default_generator.manual_seed(123)
        with torch.autocast("cpu", dtype=dtype):
            actual = model.gibbs_sample(num_steps=4, **args)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.rand(8), next_draw)


def test_mixed_gibbs_operands_can_still_use_autocast():
    """BF16 parameters may rely on autocast with the default FP32 initial state."""
    model = make_model(torch.bfloat16)
    with torch.random.fork_rng(devices=[]), torch.autocast("cpu", dtype=torch.bfloat16):
        samples = model.gibbs_sample(num_steps=1, num_sample=8)
    assert samples.shape == (8, 3)
    assert torch.all((samples == 0) | (samples == 1))
