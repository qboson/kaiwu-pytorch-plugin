"""Tests for training QDiffusion and EnergyModel from torch.inference_mode() inputs."""

import numpy as np
import torch
from torch import nn

from kaiwu.torch_plugin.quantum_ai.qdiffusion import (
    EnergyModel,
    QDiffusion,
    QDiffusionConfig,
    SequenceTokenSpec,
)


class _DummySampler:
    def solve(self, matrix):
        return np.ones((2, matrix.shape[0]), dtype=np.float32)


class _ToyProposal(nn.Module):
    def __init__(self, vocab: int = 8) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, 6)
        self.head = nn.Linear(6, vocab)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.head(self.emb(input_ids))


class _ToyEnergy(EnergyModel):
    def __init__(self, vocab: int = 8) -> None:
        super().__init__(bm_num_visible=4, bm_num_hidden=2, sampler=_DummySampler())
        self.emb = nn.Embedding(vocab, 4)
        self.proj = nn.Linear(4, 4)

    def score_conditioned(
        self,
        noisy_tokens: torch.Tensor,
        candidate_tokens: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        del noisy_tokens, attention_mask
        feat = self.proj(self.emb(candidate_tokens).mean(dim=1))
        return self.score_visible_logits(feat)


def _make_qdiffusion(freeze_proposal: bool = True) -> QDiffusion:
    spec = SequenceTokenSpec(mask_id=0, pad_id=1, bos_id=2, eos_id=3)
    cfg = QDiffusionConfig(
        num_diffusion_timesteps=10,
        num_candidates=2,
        use_coupled_sampling=False,
    )
    return QDiffusion(
        _ToyProposal(),
        _ToyEnergy(),
        spec,
        cfg,
        freeze_proposal=freeze_proposal,
    )


def test_qdiffusion_objective_trains_from_inference_mode_targets():
    """QDiffusion.objective must backprop identically from inference-mode targets."""
    torch.manual_seed(0)
    qd_ref = _make_qdiffusion(freeze_proposal=True)
    qd_inf = _make_qdiffusion(freeze_proposal=True)
    qd_inf.load_state_dict(qd_ref.state_dict())

    with torch.inference_mode():
        tokens_inf = torch.tensor([[2, 4, 5, 6, 3], [2, 5, 6, 4, 3]])
    tokens_ref = tokens_inf.clone()

    torch.manual_seed(17)
    out_ref = qd_ref.objective({"targets": tokens_ref})
    out_ref["energy_objective"].mean().backward()

    torch.manual_seed(17)
    out_inf = qd_inf.objective({"targets": tokens_inf})
    out_inf["energy_objective"].mean().backward()

    assert not out_inf["targets"].is_inference()
    torch.testing.assert_close(out_inf["energy_objective"], out_ref["energy_objective"])
    for (name, p_inf), (_, p_ref) in zip(
        qd_inf.energy_model.named_parameters(), qd_ref.energy_model.named_parameters()
    ):
        assert p_inf.grad is not None, f"Missing gradient for {name}"
        torch.testing.assert_close(p_inf.grad, p_ref.grad)


def test_qdiffusion_energy_and_energy_model_forward_with_inference_mode_inputs():
    """Direct QDiffusion.energy and EnergyModel.forward should backprop from inference tensors."""
    torch.manual_seed(3)
    qd = _make_qdiffusion(freeze_proposal=True)
    with torch.inference_mode():
        noisy = torch.tensor([[2, 0, 5, 0, 3], [2, 5, 0, 4, 3]])
        cand = torch.tensor([[2, 4, 5, 6, 3], [2, 5, 6, 4, 3]])
        mask = cand.ne(1)

    qd.energy(noisy, cand).sum().backward()
    assert qd.energy_model.emb.weight.grad is not None

    qd.zero_grad()
    qd.energy_model(noisy, cand, mask).sum().backward()
    assert qd.energy_model.emb.weight.grad is not None


def test_qdiffusion_forward_trains_from_inference_mode_when_proposal_unfrozen():
    """Unfrozen proposal forward should backprop from inference-mode token tensors."""
    torch.manual_seed(5)
    qd = _make_qdiffusion(freeze_proposal=False)
    with torch.inference_mode():
        tokens_inf = torch.tensor([[2, 4, 5, 6, 3], [2, 5, 6, 4, 3]])

    logits = qd(tokens_inf)
    logits.sum().backward()
    assert qd.proposal_model.emb.weight.grad is not None

    with torch.inference_mode():
        logits_eval = qd(tokens_inf)
    assert not logits_eval.requires_grad
