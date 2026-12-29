"""Regression tests for excluding reserved x_id from editable masks."""

import torch
from torch import nn

from kaiwu.torch_plugin.quantum_ai.qdiffusion import (
    QDiffusion,
    QDiffusionConfig,
    SequenceTokenSpec,
)


class _DummyModule(nn.Module):
    def forward(self, x, **kwargs):
        del kwargs
        return x


def test_get_non_special_symbol_mask_excludes_x_id():
    """Reserved x_id positions must be excluded from editable_token_mask."""
    spec = SequenceTokenSpec(mask_id=0, pad_id=9, bos_id=8, eos_id=7, x_id=5)
    model = QDiffusion(
        _DummyModule(), _DummyModule(), spec, QDiffusionConfig(), freeze_proposal=False
    )

    tokens = torch.tensor([[8, 1, 5, 2, 7, 9]])
    editable = model.get_non_special_symbol_mask(tokens)
    assert torch.equal(editable, torch.tensor([[False, True, False, True, False, False]]))

    state = model.initialize_state(tokens)
    assert state["output_tokens"][0, 2].item() == 5
    assert state["output_tokens"][0, 1].item() == 0
    assert state["output_tokens"][0, 3].item() == 0


def test_get_non_special_symbol_mask_when_x_id_is_none():
    """When x_id is None, behavior for regular tokens is unchanged."""
    spec = SequenceTokenSpec(mask_id=0, pad_id=9, bos_id=8, eos_id=7, x_id=None)
    model = QDiffusion(
        _DummyModule(), _DummyModule(), spec, QDiffusionConfig(), freeze_proposal=False
    )

    tokens = torch.tensor([[8, 1, 5, 2, 7, 9]])
    editable = model.get_non_special_symbol_mask(tokens)
    assert torch.equal(editable, torch.tensor([[False, True, True, True, False, False]]))
