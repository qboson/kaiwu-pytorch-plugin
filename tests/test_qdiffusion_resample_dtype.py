"""Regression tests for QDiffusion repetition resampling across model dtypes."""

import pytest
import torch
from torch import nn

from kaiwu.torch_plugin.qdiffusion import (
    EnergyModel,
    QDiffusion,
    QDiffusionConfig,
    SequenceTokenSpec,
)


class RepeatingThenRefiningProposal(nn.Module):
    """Triggers repetition collapse on the first pass and refines on resampling."""

    def __init__(self, vocab_size: int = 10) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 2)
        self.proj = nn.Linear(2, vocab_size)
        self.calls: list[torch.Tensor] = []

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        self.calls.append(tokens.detach().clone())
        # Anchor output dtype to module parameters like real backbones do.
        base = self.proj(self.embedding(tokens))
        logits = torch.full_like(base, -100.0)
        if len(self.calls) == 1:
            logits[..., 5] = 100.0
        else:
            logits[..., 6] = 100.0
        return logits


class LinearEnergy(EnergyModel):
    """Minimal EnergyModel whose parameters follow parent dtype conversions."""

    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.1))

    def score_conditioned(
        self,
        noisy_tokens: torch.Tensor,
        candidate_tokens: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        del noisy_tokens
        return (
            (candidate_tokens * attention_mask)
            .to(dtype=self.scale.dtype)
            .sum(dim=-1, keepdim=True)
            * self.scale
        )


def _make_model():
    proposal = RepeatingThenRefiningProposal()
    energy = LinearEnergy()
    model = QDiffusion(
        proposal_model=proposal,
        energy_model=energy,
        token_spec=SequenceTokenSpec(mask_id=3, pad_id=0, bos_id=1, eos_id=2),
        config=QDiffusionConfig(
            num_candidates=1,
            proposal_temperature=0.0,
            proposal_noise_scale=0.0,
            resample_ratio=0.25,
            disable_resample=False,
        ),
        device="cpu",
        freeze_proposal=False,
    )
    return model, proposal


@pytest.mark.parametrize(
    "method,dtype",
    [
        ("double", torch.float64),
        ("half", torch.float16),
        ("bfloat16", torch.bfloat16),
    ],
)
@pytest.mark.parametrize("api", ["generate", "step"])
def test_resampling_succeeds_after_non_float32_model_conversion(method, dtype, api):
    """QDiffusion repetition resampling must align proposal logits with decode scores."""
    torch.manual_seed(0)
    model, proposal = _make_model()
    assert getattr(model, method)() is model
    assert model.dtype == dtype

    inputs = torch.tensor([[1, 5, 5, 5, 7, 2, 0]], dtype=torch.long)
    if api == "generate":
        state = model.generate(inputs, max_steps=1, return_state=True)
    else:
        state = model.step(model.initialize_state(inputs, max_steps=1))

    assert len(proposal.calls) == 2
    assert state["output_tokens"].tolist() == [[1, 6, 6, 6, 6, 2, 0]]
    assert state["output_scores"].dtype == torch.float32
    assert torch.isfinite(state["output_scores"]).all()
