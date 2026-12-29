"""Pending tokens when a caller relaxes QDiffusion decoding constraints."""

import pytest
import torch
from torch import nn

from kaiwu.torch_plugin.quantum_ai.qdiffusion import (
    EnergyModel,
    QDiffusion,
    QDiffusionConfig,
    SequenceTokenSpec,
)


@pytest.mark.parametrize("fixed_at_start", [False, True])
def test_step_fills_mask_tokens_released_for_the_last_step(monkeypatch, fixed_at_start):
    """Only the first row releases its placeholder after the first step."""
    scored = []

    def score(noisy_tokens, candidate_tokens, attention_mask):
        del noisy_tokens, attention_mask
        scored.append(candidate_tokens.clone())
        return candidate_tokens.float().sum(dim=1)

    logits = torch.zeros(8, 8)
    logits[:, 5] = 2.0
    energy = EnergyModel()
    monkeypatch.setattr(energy, "score_conditioned", score)
    generator = QDiffusion(
        nn.Embedding.from_pretrained(logits),
        energy,
        SequenceTokenSpec(mask_id=3, pad_id=0, bos_id=1, eos_id=2),
        QDiffusionConfig(proposal_noise_scale=0.0, disable_resample=True),
    )
    tokens = torch.tensor([[1, 3, 6, 2, 0], [1, 3, 7, 2, 0]])
    fixed = tokens.eq(3) | tokens.ge(6)
    initial = fixed if fixed_at_start else tokens.ge(6)
    state = generator.initialize_state(tokens, partial_masks=initial, max_steps=2)
    held = generator.step(state, partial_masks=fixed)
    torch.testing.assert_close(held["output_tokens"], tokens)
    assert not held["output_masks"].any()

    released = fixed.clone()
    released[0, 1] = False
    final = generator.step(held, partial_masks=released)
    expected = torch.tensor([[1, 5, 6, 2, 0], [1, 3, 7, 2, 0]])
    torch.testing.assert_close(scored[-1], expected)
    torch.testing.assert_close(final["output_tokens"], expected)
    assert not final["output_masks"].any()
    assert not held["output_masks"].any()
