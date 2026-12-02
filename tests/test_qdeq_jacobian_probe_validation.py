"""Regression tests for QDEQ Jacobian probe-count validation."""

# pylint: disable=import-outside-toplevel,redefined-outer-name

import importlib
import sys
from pathlib import Path

import pytest
import torch

pytest.importorskip("kaiwu")


@pytest.fixture(scope="module")
def qdeq_class():
    """Load QDEQ from this checkout's local source tree."""
    src_root = Path(__file__).resolve().parents[1] / "src"
    sys.path.insert(0, str(src_root))
    import kaiwu

    kaiwu_src_path = str(src_root / "kaiwu")
    if kaiwu_src_path not in kaiwu.__path__:
        kaiwu.__path__ = [kaiwu_src_path, *kaiwu.__path__]
    return importlib.import_module("kaiwu.torch_plugin.qdeq").QDEQ


@pytest.mark.parametrize("vecs", [0, -1, 1.5, True])
def test_jacobian_loss_rejects_invalid_probe_count(qdeq_class, vecs):
    """Invalid probe counts must not yield NaN, no-op losses, or generic errors."""
    z_star = torch.ones(2, requires_grad=True)
    new_z = z_star.square()

    with pytest.raises(ValueError, match="vecs.*positive integer"):
        qdeq_class.jacobian_loss(new_z, z_star, vecs=vecs)


def test_jacobian_loss_accepts_a_positive_integer(qdeq_class):
    """One positive probe still produces a differentiable finite estimate."""
    z_star = torch.ones(2, requires_grad=True)
    new_z = z_star.square()

    loss = qdeq_class.jacobian_loss(new_z, z_star, vecs=1)

    assert torch.isfinite(loss)
    assert loss.requires_grad
