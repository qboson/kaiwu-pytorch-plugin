"""Energy scoring must dispatch through the energy model's module call."""

import pytest
import torch
from torch import nn

from kaiwu.torch_plugin.qdiffusion import EnergyModel, QDiffusion, SequenceTokenSpec


class _Proposal(nn.Module):
    def forward(self, noisy_tokens, **kwargs):
        del kwargs
        return noisy_tokens.float()


class _Energy(EnergyModel):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(2.0))

    def score_conditioned(self, noisy_tokens, candidate_tokens, attention_mask):
        del noisy_tokens
        return (
            (candidate_tokens * attention_mask).float().sum(dim=1, keepdim=True)
            * self.weight
        )


def _model(energy=None):
    return QDiffusion(
        _Proposal(),
        energy if energy is not None else _Energy(),
        SequenceTokenSpec(mask_id=3, pad_id=0, bos_id=1, eos_id=2, x_id=4),
        freeze_proposal=False,
    )


def test_energy_triggers_energy_model_forward_hooks():
    energy = _Energy()
    events = []
    energy.register_forward_pre_hook(
        lambda module, args: events.append(("pre", tuple(args[0].shape)))
    )
    energy.register_forward_hook(
        lambda module, args, output: events.append(("post", tuple(output.shape)))
    )
    model = _model(energy)
    tokens = torch.tensor([[4, 5], [6, 7]])

    scores = model.energy(tokens, tokens)

    assert events == [("pre", (2, 2)), ("post", (2, 1))]
    assert torch.equal(scores, torch.tensor([[18.0], [26.0]]))


def test_energy_uses_energy_model_forward_override():
    class _ForwardOverride(EnergyModel):
        def forward(self, noisy_tokens, candidate_tokens, attention_mask):
            del noisy_tokens, attention_mask
            return candidate_tokens.float().sum(dim=1, keepdim=True) + 1.0

        def score_conditioned(self, noisy_tokens, candidate_tokens, attention_mask):
            raise AssertionError("energy() must call the module, not score_conditioned")

    model = _model(_ForwardOverride())
    tokens = torch.tensor([[4, 5]])

    assert torch.equal(model.energy(tokens, tokens), torch.tensor([[10.0]]))


def test_energy_values_and_mask_default_unchanged():
    model = _model()
    noisy = torch.tensor([[1, 2], [3, 4]])
    candidates = torch.tensor([[4, 5], [6, 7]])
    mask = torch.tensor([[True, False], [True, True]])

    assert torch.equal(model.energy(noisy, candidates, mask), torch.tensor([[8.0], [26.0]]))
    assert torch.equal(model.energy(noisy, candidates), torch.tensor([[18.0], [26.0]]))


@pytest.mark.parametrize("bad_scores", [None, torch.zeros(2, 2), torch.zeros(3, 1)])
def test_energy_still_rejects_invalid_scores(bad_scores):
    class _BadEnergy(EnergyModel):
        def score_conditioned(self, noisy_tokens, candidate_tokens, attention_mask):
            del noisy_tokens, candidate_tokens, attention_mask
            return bad_scores

    model = _model(_BadEnergy())
    tokens = torch.tensor([[4, 5], [6, 7]])

    with pytest.raises(ValueError, match="one scalar energy per candidate"):
        model.energy(tokens, tokens)
