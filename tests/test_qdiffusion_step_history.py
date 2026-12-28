"""Regression tests ensuring QDiffusion decode history matches post-remasking states."""

import pytest
import torch
from torch import nn

from kaiwu.torch_plugin.qdiffusion import (
    EnergyModel,
    QDiffusion,
    QDiffusionConfig,
    SequenceTokenSpec,
)


class StepVaryingProposal(nn.Module):
    """Deterministic proposal whose preferred token depends on remaining masks."""

    def __init__(self, vocab_size: int = 8, mask_id: int = 3) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.mask_id = mask_id
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Return higher confidence at later positions and switch tokens after step 1."""
        batch, length = tokens.shape
        logits = torch.full(
            (batch, length, self.vocab_size),
            -10.0,
            dtype=torch.float32,
            device=tokens.device,
        )
        num_masks = int(tokens.eq(self.mask_id).sum().item())
        preferred = 5 if num_masks >= 4 else 6
        for pos in range(length):
            logits[:, pos, preferred] = 2.0 + 0.5 * pos
            logits[:, pos, 7] = 1.0
        return logits + 0.0 * self.dummy


class ZeroEnergy(EnergyModel):
    """Constant zero energy model for deterministic reranking tests."""

    def score_conditioned(
        self,
        noisy_tokens: torch.Tensor,
        candidate_tokens: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        del noisy_tokens, attention_mask
        return torch.zeros(
            (candidate_tokens.size(0), 1),
            dtype=torch.float32,
            device=candidate_tokens.device,
        )


def _make_model(decoding_strategy: str = "reparam-uncond-deterministic-linear") -> QDiffusion:
    spec = SequenceTokenSpec(mask_id=3, pad_id=0, bos_id=1, eos_id=2, x_id=4)
    config = QDiffusionConfig(
        num_candidates=1,
        proposal_temperature=0.0,
        proposal_noise_scale=0.0,
        disable_resample=True,
        decoding_strategy=decoding_strategy,
    )
    return QDiffusion(
        StepVaryingProposal(),
        ZeroEnergy(),
        spec,
        config,
        freeze_proposal=False,
    )


@pytest.mark.parametrize(
    "decoding_strategy",
    [
        "reparam-uncond-deterministic-linear",
        "reparam-uncond-deterministic-cosine",
        "reparam-cond-deterministic-linear",
        "reparam-cond-deterministic-cosine",
        "reparam-uncond-stochastic1.0-linear",
    ],
)
def test_step_history_matches_post_remasking_state_every_step(decoding_strategy: str) -> None:
    """Every recorded history frame must match the actual post-remasking output_tokens."""
    torch.manual_seed(0)
    model = _make_model(decoding_strategy=decoding_strategy)
    tokens = torch.tensor([[1, 5, 5, 5, 5, 2]], dtype=torch.long)

    state = model.initialize_state(tokens, max_steps=4)
    recorded_outputs = [state["output_tokens"].clone()]
    assert len(state["history"]) == 1
    assert torch.equal(state["history"][0], state["output_tokens"])

    for step_idx in range(1, 5):
        state = model.step(state)
        recorded_outputs.append(state["output_tokens"].clone())
        assert len(state["history"]) == step_idx + 1
        assert torch.equal(state["history"][-1], state["output_tokens"])

    for idx, expected in enumerate(recorded_outputs):
        assert torch.equal(state["history"][idx], expected)


def test_generate_return_state_final_history_matches_final_output_and_remasking() -> None:
    """Intermediate frames retain remasked tokens and final history[-1] equals output_tokens."""
    model = _make_model("reparam-uncond-deterministic-linear")
    tokens = torch.tensor([[1, 5, 5, 5, 5, 2]], dtype=torch.long)

    state = model.generate(tokens, max_steps=4, return_state=True)

    assert len(state["history"]) == 5
    # Step 1 unmasks only position 4 (highest confidence) and remasks positions 1..3.
    assert torch.equal(state["history"][1], torch.tensor([[1, 3, 3, 3, 5, 2]]))
    # Position 4 stayed accepted as token 5 while positions 1..3 became token 6.
    expected_final = torch.tensor([[1, 6, 6, 6, 5, 2]])
    assert torch.equal(state["output_tokens"], expected_final)
    assert torch.equal(state["history"][-1], state["output_tokens"])


def test_step_history_preserves_partial_masks_and_snapshot_isolation() -> None:
    """History snapshots stay isolated from caller mutations and honor partial_masks."""
    model = _make_model("reparam-uncond-deterministic-linear")
    tokens = torch.tensor([[1, 7, 5, 5, 5, 2, 0]], dtype=torch.long)
    partial_masks = torch.tensor([[False, True, False, False, False, False, False]])

    state0 = model.initialize_state(tokens, partial_masks=partial_masks, max_steps=3)
    state1 = model.step(state0)

    # Input state history must not be mutated in place.
    assert len(state0["history"]) == 1
    assert len(state1["history"]) == 2
    assert torch.equal(state1["history"][-1], state1["output_tokens"])
    # Fixed partial-mask token and BOS/EOS/PAD remain intact across recorded frames.
    for frame in state1["history"]:
        assert int(frame[0, 0]) == 1
        assert int(frame[0, 1]) == 7
        assert int(frame[0, 5]) == 2
        assert int(frame[0, 6]) == 0

    # Mutating returned output_tokens must not corrupt history[-1].
    snapshot_before = state1["history"][-1].clone()
    state1["output_tokens"].fill_(0)
    assert torch.equal(state1["history"][-1], snapshot_before)
