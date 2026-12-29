"""Linear remasking should spend its exact budget before committing a color."""

import torch
from torch import nn

from kaiwu.torch_plugin.quantum_ai.qdiffusion import (
    EnergyModel,
    QDiffusion,
    QDiffusionConfig,
    SequenceTokenSpec,
)


class CopyRightNeighbor(nn.Module):
    """Confidence increases strictly to the right, where the boundary is blue."""

    def forward(self, tokens):
        """Choose blue (5) next to blue, red (4) next to a mask or red."""
        blue = nn.functional.pad(tokens[:, 1:], (0, 1), value=5).eq(5)
        strength = torch.linspace(0.25, 3.75, tokens.size(1))
        logits = torch.zeros(*tokens.shape, 6)
        logits[..., 5] = torch.where(blue, strength, -strength)
        return logits


def test_linear_schedule_keeps_one_color_decision_per_step(monkeypatch):
    """Rounding the ninth cutoff down releases two dependent cells together."""
    def score(noisy_tokens, candidate_tokens, attention_mask):
        del candidate_tokens, attention_mask
        return torch.zeros(noisy_tokens.size(0))

    energy = EnergyModel()
    monkeypatch.setattr(energy, "score_conditioned", score)
    model = QDiffusion(
        CopyRightNeighbor(),
        energy,
        SequenceTokenSpec(mask_id=3, pad_id=0, bos_id=1, eos_id=2),
        QDiffusionConfig(proposal_noise_scale=0.0, disable_resample=True),
    )
    tokens = torch.full((2, 22), 4)
    tokens[1, :6] = 0
    state = model.initialize_state(tokens, max_steps=22)
    counts = []
    with torch.random.fork_rng(devices=[]):
        for _ in range(22):
            state = model.step(state)
            counts.append(state["output_masks"].sum(dim=1))

    # Every newly committed cell must see a blue neighbor on the previous step.
    torch.testing.assert_close(state["output_tokens"], tokens.masked_fill(tokens.eq(4), 5))
    # At t=9 the full row needs 13 masks. The padded row floors 16 * 13/22 to 9.
    expected = [[k, 16 * k // 22] for k in reversed(range(22))]
    torch.testing.assert_close(torch.stack(counts), torch.tensor(expected))
