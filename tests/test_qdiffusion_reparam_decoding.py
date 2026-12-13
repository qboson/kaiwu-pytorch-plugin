"""Regression tests for skeptical remasking precision and editable boundaries."""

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


class PositionProposal(nn.Module):
    """Provide distinct, deterministic confidence scores at each position."""

    def forward(self, tokens):
        logits = torch.zeros(*tokens.shape, 8, device=tokens.device)
        logits[..., 5] = torch.arange(tokens.size(1), device=tokens.device) * 0.3 + 0.1
        return logits


class ZeroEnergy(EnergyModel):
    """Use a single candidate without requiring a solver or license."""

    def score_conditioned(self, noisy_tokens, candidate_tokens, attention_mask):
        return torch.zeros(candidate_tokens.size(0), 1, device=candidate_tokens.device)


def make_model(strategy):
    return QDiffusion(
        PositionProposal(), ZeroEnergy(),
        SequenceTokenSpec(pad_id=0, bos_id=1, eos_id=2, mask_id=3),
        QDiffusionConfig(
            disable_resample=True, proposal_noise_scale=0, decoding_strategy=strategy
        ),
    )


@pytest.mark.parametrize("condition", ["cond", "uncond"])
@pytest.mark.parametrize("mode", ["deterministic", "stochastic5000.0"])
def test_large_scores_only_remask_editable_positions(condition, mode):
    model = make_model(f"reparam-{condition}-{mode}-linear")
    tokens = torch.tensor([[1, 7, 5, 6, 7, 5, 6, 7, 2, 0],
                           [1, 7, 5, 6, 7, 5, 6, 7, 2, 0]])
    partial = torch.zeros_like(tokens, dtype=torch.bool)
    partial[:, 1] = True
    editable = model.get_non_special_symbol_mask(tokens, partial_masks=partial)
    editable[1] = False
    # Both already decoded and still noisy positions participate in remasking.
    still_noisy = editable.clone()
    still_noisy[:, 2::2] = False
    scores = torch.arange(tokens.numel(), dtype=torch.float32).view_as(tokens) + 20000
    original_tokens, original_scores = tokens.clone(), scores.clone()
    torch.manual_seed(0)

    noisy, result, result_scores = model._reparam_decoding(
        tokens, scores, tokens.clone(), scores - 1,
        model.config.decoding_strategy, still_noisy, editable,
        t=1, max_step=4, noise=model.mask_id,
    )

    torch.testing.assert_close(result[~editable], original_tokens[~editable])
    torch.testing.assert_close(result_scores[~editable], original_scores[~editable])
    assert not noisy[~editable].any()
    assert noisy.sum(1).tolist() == [4, 0]
    assert result[noisy].eq(model.mask_id).all()
    assert result_scores[noisy].eq(-math.inf).all()


def test_stochastic_public_steps_preserve_special_tokens_and_fixed_prompt():
    model = make_model("reparam-uncond-stochastic5000.0-linear")
    tokens = torch.tensor([[1, 7, 5, 6, 7, 5, 6, 7, 2, 0]])
    partial = torch.zeros_like(tokens, dtype=torch.bool)
    partial[:, 1] = True
    editable = model.get_non_special_symbol_mask(tokens, partial_masks=partial)
    state = model.initialize_state(tokens, partial_masks=partial, max_steps=4)
    torch.manual_seed(0)

    for _ in range(4):
        state = model.step(state)
        torch.testing.assert_close(state["output_tokens"][~editable], tokens[~editable])
        assert state["output_scores"][~editable].eq(0).all()
        assert not state["output_masks"][~editable].any()
    assert not state["output_masks"].any()
    assert not state["output_tokens"][editable].eq(model.mask_id).any()


@pytest.mark.parametrize("dtype,max_steps", [
    (torch.float16, 500), (torch.bfloat16, 500), (torch.float32, 10000),
])
@pytest.mark.parametrize("special_tokens", [False, True])
def test_cosine_cutoff_tracks_schedule_independently_of_score_dtype(dtype, max_steps, special_tokens):
    model = make_model("reparam-uncond-deterministic-cosine")
    content = [5, 6, 7, 5, 6, 7, 5, 6]
    tokens = torch.tensor([[1] + content + [2, 0]] if special_tokens else [content])
    state = model.initialize_state(tokens, max_steps=max_steps)
    state["output_scores"] = state["output_scores"].to(dtype)
    editable = model.get_non_special_symbol_mask(tokens)

    for t in range(1, 4):
        state = model.step(state)
        expected_count = math.floor(len(content) * math.cos(t / max_steps * math.pi * 0.5))
        assert state["output_masks"].sum().item() == expected_count
        assert state["output_tokens"][editable].eq(model.mask_id).sum().item() == expected_count
        assert state["output_scores"].dtype == dtype
        torch.testing.assert_close(state["output_tokens"][~editable], tokens[~editable])

    state["step"] = max_steps - 1
    state = model.step(state)
    assert not state["output_masks"].any()
    assert state["output_tokens"][editable].eq(5).all()


@pytest.mark.parametrize("mode", ["deterministic", "stochastic1.0"])
def test_cosine_rate_rounding_to_one_safely_remasks_full_rows(mode):
    model = make_model(f"reparam-uncond-{mode}-cosine")
    tokens = torch.tensor([[5, 6, 7], [1, 7, 2], [1, 2, 0]])
    editable = model.get_non_special_symbol_mask(tokens)
    scores = torch.tensor([[1., 2., math.inf], [3., 4., 5.], [6., 7., 8.]])
    # Even float64 cosine rounds to exactly one at this valid first step.
    noisy, result, result_scores = model._reparam_decoding(
        tokens.clone(), scores.clone(), tokens.clone(), scores.clone(),
        model.config.decoding_strategy, editable.clone(), editable,
        t=1, max_step=10**10, noise=model.mask_id,
    )

    torch.testing.assert_close(noisy, editable)
    torch.testing.assert_close(result, tokens.masked_fill(editable, model.mask_id))
    torch.testing.assert_close(result_scores, scores.masked_fill(editable, -math.inf))
