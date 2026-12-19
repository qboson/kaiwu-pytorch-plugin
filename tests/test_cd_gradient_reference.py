"""Check the expected CD update against the exact equilibrium gradient."""

from pathlib import Path
import runpy

import torch


EXAMPLE = Path(__file__).resolve().parents[1] / "example/rbm_digits/cd_gradient_reference.py"


def test_cd_reference_distinguishes_truncation_from_sampling_noise():
    exact, rows = runpy.run_path(str(EXAMPLE))["compare_updates"]([1, 32])
    assert rows[0][2] > 1e-3
    torch.testing.assert_close(rows[1][1], exact, atol=1e-10, rtol=0)
    assert torch.isfinite(exact).all()
