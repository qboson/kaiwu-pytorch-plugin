"""Regression tests for QDiffusion's standalone sampling helpers."""

import importlib.util
from pathlib import Path

import pytest
import torch

_SAMPLING_PATH = (
    Path(__file__).resolve().parents[1]
    / "src/kaiwu/torch_plugin/quantum_ai/_qdiffusion_sampling.py"
)
_SPEC = importlib.util.spec_from_file_location("qdiffusion_sampling_helpers", _SAMPLING_PATH)
_SAMPLING = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_SAMPLING)
topk_masking = _SAMPLING.topk_masking


@pytest.mark.parametrize(
    "scores,cutoff,expected",
    [
        ([0.0, 0.0, 0.0, 0.0], 2, [True, True, False, False]),
        ([0.0, 0.0, 1.0, 1.0], 2, [True, True, False, False]),
        ([1.0, 2.0, 3.0], 0, [False, False, False]),
        ([1.0, 2.0, 3.0], 3, [True, True, True]),
    ],
)
def test_topk_masking_selects_exact_cutoff_when_scores_tie(scores, cutoff, expected):
    actual = topk_masking(
        torch.tensor([scores]), torch.tensor([[cutoff]])
    )
    torch.testing.assert_close(actual, torch.tensor([expected]))


def test_topk_masking_applies_a_separate_cutoff_to_each_batch_row():
    scores = torch.zeros((3, 5))
    cutoffs = torch.tensor([[0], [2], [5]])

    actual = topk_masking(scores, cutoffs)

    torch.testing.assert_close(
        actual.sum(dim=-1), torch.tensor([0, 2, 5])
    )
