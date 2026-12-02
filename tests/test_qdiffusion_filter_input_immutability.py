"""Regression tests for QDiffusion logit filtering."""

# pylint: disable=import-outside-toplevel,redefined-outer-name

import importlib
import sys
from pathlib import Path

import pytest
import torch

pytest.importorskip("kaiwu")


@pytest.fixture(scope="module")
def filtering_helper():
    """Load the repository's sampling helper rather than an installed copy."""
    src_root = Path(__file__).resolve().parents[1] / "src"
    sys.path.insert(0, str(src_root))
    import kaiwu

    kaiwu_src_path = str(src_root / "kaiwu")
    if kaiwu_src_path not in kaiwu.__path__:
        kaiwu.__path__ = [kaiwu_src_path, *kaiwu.__path__]
    return importlib.import_module("kaiwu.torch_plugin._qdiffusion_sampling")


def test_top_k_filtering_does_not_mutate_input_logits(filtering_helper):
    """Filter a view while preserving the caller's proposal logits."""
    logits = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    original = logits.clone()

    filtered = filtering_helper.top_k_top_p_filtering(
        logits, top_k=2, top_p=1.0
    )

    torch.testing.assert_close(logits, original)
    assert torch.isneginf(filtered[0, :2]).all()
    torch.testing.assert_close(filtered[0, 2:], torch.tensor([3.0, 4.0]))
