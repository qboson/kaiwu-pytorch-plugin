# -*- coding: utf-8 -*-
"""Regression tests for QDiffusion._reparam_decoding guards and cutoff precision."""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from kaiwu.torch_plugin.qdiffusion import (
    EnergyModel,
    QDiffusion,
    QDiffusionConfig,
    SequenceTokenSpec,
)


class _ConstantProposal(nn.Module):
    """Deterministic proposal preferring ordinary token 5 over token 6."""

    def __init__(self, vocab_size: int = 8) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, tokens: torch.Tensor, **kwargs) -> torch.Tensor:
        del kwargs
        logits = torch.zeros(
            *tokens.shape,
            self.vocab_size,
            dtype=self.dummy.dtype,
            device=tokens.device,
        )
        # Strictly separated per-position confidence well away from log_softmax saturation
        # so float16/bfloat16 step_scores remain distinct without ties.
        pos_offset = torch.linspace(
            -1.5, 2.0, steps=tokens.size(1), dtype=self.dummy.dtype, device=tokens.device
        )
        logits[..., 5] = pos_offset
        logits[..., 6] = 0.0
        logits[..., 7] = 0.0
        return logits


class _ZeroEnergy(EnergyModel):
    """Minimal zero-energy model for offline decoding tests."""

    def score_conditioned(
        self,
        noisy_tokens: torch.Tensor,
        candidate_tokens: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        del noisy_tokens, attention_mask
        return torch.zeros(candidate_tokens.size(0), 1, device=candidate_tokens.device)


def _make_model(
    decoding_strategy: str,
    proposal_noise_scale: float = 0.05,
) -> QDiffusion:
    token_spec = SequenceTokenSpec(pad_id=0, bos_id=1, eos_id=2, mask_id=3)
    config = QDiffusionConfig(
        num_candidates=1,
        proposal_temperature=0.0,
        proposal_noise_scale=proposal_noise_scale,
        disable_resample=True,
        decoding_strategy=decoding_strategy,
    )
    return QDiffusion(_ConstantProposal(), _ZeroEnergy(), token_spec, config)


@pytest.mark.parametrize(
    "strategy",
    [
        "reparam-uncond-deterministic-linear",
        "reparam-cond-deterministic-linear",
    ],
)
def test_reparam_decoding_preserves_non_editable_tokens_for_large_scores(strategy: str):
    """Scores above 1000.0 must never cause BOS/EOS/PAD or partial_masks to be remasked."""
    model = _make_model(strategy)
    input_tokens = torch.tensor([[1, 7, 5, 6, 7, 5, 2, 0]], dtype=torch.long)
    partial_masks = torch.tensor(
        [[False, True, False, False, False, False, False, False]],
        dtype=torch.bool,
    )
    state = model.initialize_state(input_tokens, partial_masks=partial_masks, max_steps=4)
    editable_mask = model.get_non_special_symbol_mask(
        state["output_tokens"], partial_masks=partial_masks
    )
    step_tokens = torch.tensor([[1, 7, 5, 5, 5, 5, 2, 0]], dtype=torch.long)
    step_scores = torch.tensor(
        [[0.0, 0.0, 1200.0, 1300.0, 1400.0, 1500.0, 0.0, 0.0]],
        dtype=torch.float32,
    )

    new_mask, new_tokens, new_scores = model._reparam_decoding(
        output_tokens=state["output_tokens"].clone(),
        output_scores=state["output_scores"].clone(),
        step_tokens=step_tokens,
        step_scores=step_scores,
        decoding_strategy=strategy,
        still_noisy_mask=state["output_masks"],
        editable_token_mask=editable_mask,
        t=1,
        max_step=4,
        noise=model.mask_id,
    )

    # Fixed/special positions (0=BOS, 1=partial_mask, 6=EOS, 7=PAD) must never be remasked.
    assert new_tokens[0, 0].item() == 1
    assert new_tokens[0, 1].item() == 7
    assert new_tokens[0, 6].item() == 2
    assert new_tokens[0, 7].item() == 0
    assert not new_mask[0, ~editable_mask[0]].any()
    # Exactly floor(4 * 0.75) = 3 lowest-score editable positions (indices 2, 3, 4) stay masked.
    assert new_mask[0].tolist() == [False, False, True, True, True, False, False, False]
    assert new_tokens[0].tolist() == [1, 7, 3, 3, 3, 5, 2, 0]
    assert new_scores[0, 5].item() == pytest.approx(1500.0)


def test_stochastic_generate_preserves_special_and_partial_mask_tokens():
    """Large stochastic Gumbel scales must never overwrite BOS, EOS, PAD, or partial_masks."""
    model = _make_model("reparam-uncond-stochastic5000.0-linear")
    input_tokens = torch.tensor([[1, 7, 5, 6, 7, 5, 6, 7, 2, 0]], dtype=torch.long)
    partial_masks = torch.tensor(
        [[False, True, False, False, False, False, False, False, False, False]],
        dtype=torch.bool,
    )
    torch.manual_seed(0)
    state = model.initialize_state(input_tokens, partial_masks=partial_masks, max_steps=4)
    for _ in range(4):
        state = model.step(state, partial_masks=partial_masks)
        tokens = state["output_tokens"][0]
        masks = state["output_masks"][0]
        assert tokens[0].item() == 1
        assert tokens[1].item() == 7
        assert tokens[8].item() == 2
        assert tokens[9].item() == 0
        assert not masks[0].item()
        assert not masks[1].item()
        assert not masks[8].item()
        assert not masks[9].item()

    torch.manual_seed(0)
    generated = model.generate(input_tokens, partial_masks=partial_masks, max_steps=4)
    assert generated[0, 0].item() == 1
    assert generated[0, 1].item() == 7
    assert generated[0, 8].item() == 2
    assert generated[0, 9].item() == 0


@pytest.mark.parametrize(
    "score_dtype, max_steps",
    [
        (torch.float16, 500),
        (torch.bfloat16, 500),
        (torch.float32, 10000),
    ],
    ids=["float16-500", "bfloat16-500", "float32-10000"],
)
def test_cosine_schedule_does_not_crash_on_low_precision_or_large_step_cutoff(
    score_dtype: torch.dtype,
    max_steps: int,
):
    """Cosine cutoff_len must use float64 arithmetic so step 1 never rounds up to seq_len."""
    torch.manual_seed(0)
    model = _make_model("reparam-uncond-deterministic-cosine")
    input_tokens = torch.tensor([[5, 6, 7, 5, 6, 7, 5, 6]], dtype=torch.long)
    state = model.initialize_state(input_tokens, max_steps=max_steps)
    state["output_scores"] = state["output_scores"].to(score_dtype)

    next_state = model.step(state)

    expected_masked = int(8 * math.cos(1 / max_steps * math.pi * 0.5))
    assert expected_masked == 7
    assert int(next_state["output_masks"].sum().item()) == expected_masked
    assert int(next_state["output_tokens"].eq(model.mask_id).sum().item()) == expected_masked


@pytest.mark.parametrize("score_dtype", [torch.float16, torch.bfloat16])
def test_cosine_schedule_does_not_stall_low_precision_remasking_with_special_tokens(
    score_dtype: torch.dtype,
):
    """With BOS/EOS present, default max_steps=500 cosine decoding must unmask on step 1."""
    torch.manual_seed(0)
    model = _make_model("reparam-uncond-deterministic-cosine")
    input_tokens = torch.tensor([[1, 5, 6, 7, 5, 6, 7, 5, 6, 2]], dtype=torch.long)
    state = model.initialize_state(input_tokens, max_steps=500)
    state["output_scores"] = state["output_scores"].to(score_dtype)

    next_state = model.step(state)

    assert int(next_state["output_masks"].sum().item()) == 7
    assert next_state["output_tokens"][0, 0].item() == 1
    assert next_state["output_tokens"][0, -1].item() == 2


def test_reparam_decoding_handles_full_cutoff_and_all_fixed_sequences():
    """Full-sequence cutoff (t=0) and zero-editable sequences must both succeed safely."""
    model = _make_model("reparam-uncond-deterministic-linear")

    # All-editable sequence at t=0 -> rate=1.0 -> cutoff_len == seq_len.
    all_editable_tokens = torch.tensor([[5, 6, 7, 5]], dtype=torch.long)
    state_edit = model.initialize_state(all_editable_tokens, max_steps=4)
    editable_all = model.get_non_special_symbol_mask(state_edit["output_tokens"])
    new_mask, new_tokens, _ = model._reparam_decoding(
        output_tokens=state_edit["output_tokens"].clone(),
        output_scores=state_edit["output_scores"].clone(),
        step_tokens=all_editable_tokens.clone(),
        step_scores=torch.tensor([[-0.5, -0.4, -0.3, -0.2]]),
        decoding_strategy="reparam-uncond-deterministic-linear",
        still_noisy_mask=state_edit["output_masks"],
        editable_token_mask=editable_all,
        t=0,
        max_step=4,
        noise=model.mask_id,
    )
    assert new_mask.all()
    assert new_tokens.eq(model.mask_id).all()

    # All-fixed sequence -> zero editable tokens remain untouched.
    all_fixed_tokens = torch.tensor([[1, 2, 0, 0]], dtype=torch.long)
    state_fixed = model.initialize_state(all_fixed_tokens, max_steps=4)
    next_fixed = model.step(state_fixed)
    torch.testing.assert_close(next_fixed["output_tokens"], all_fixed_tokens)
    assert not next_fixed["output_masks"].any()


@pytest.mark.parametrize("schedule", ["linear", "cosine"])
def test_reparam_decoding_normal_float32_schedule_regression(schedule: str):
    """Normal float32 deterministic decoding follows the scheduled remasking counts."""
    model = _make_model(f"reparam-uncond-deterministic-{schedule}")
    input_tokens = torch.tensor([[1, 5, 6, 7, 5, 2, 0]], dtype=torch.long)
    state = model.initialize_state(input_tokens, max_steps=4)
    for step_idx in range(1, 5):
        state = model.step(state)
        rate = (
            1.0 - step_idx / 4
            if schedule == "linear"
            else math.cos(step_idx / 4 * math.pi * 0.5)
        )
        expected_masked = int(4 * rate)
        assert int(state["output_masks"].sum().item()) == expected_masked
        assert state["output_tokens"][0, 0].item() == 1
        assert state["output_tokens"][0, 5].item() == 2
        assert state["output_tokens"][0, 6].item() == 0
    assert not state["output_masks"].any()
