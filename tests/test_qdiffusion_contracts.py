"""Mathematical and boundary contract tests for ``QDiffusion`` and ``EnergyModel``.

Every test runs purely on CPU with explicit ``torch.device("cpu")`` tensors,
deterministic mock backbones, and RNG isolation via ``torch.random.fork_rng``.
The suite verifies ``SequenceTokenSpec`` immutability, ``QDiffusionConfig``
defaults, ``EnergyModel`` discretization/scoring/guard contracts, proposal
freezing, ``energy`` attention-mask defaults, ``get_non_special_symbol_mask``,
``objective`` coupled/uncoupled softplus algebra and gradient routing, and
``initialize_state``/``step``/``generate`` special-token preservation.
"""

from dataclasses import FrozenInstanceError
from typing import Any, List, Optional, Tuple

import numpy as np
import pytest
import torch
from torch import nn

from kaiwu.torch_plugin.quantum_ai.qdiffusion import (
    EnergyModel,
    QDiffusion,
    QDiffusionConfig,
    SequenceTokenSpec,
)

CPU_DEVICE = torch.device("cpu")
VOCAB_SIZE = 10


class _ToyProposalModel(nn.Module):
    """Minimal deterministic proposal network mapping token ids to vocab logits."""

    def __init__(self, vocab_size: int = VOCAB_SIZE) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, vocab_size)
        self.recorded_kwargs: List[dict] = []
        with torch.no_grad():
            eye = torch.eye(vocab_size, dtype=torch.float32, device=CPU_DEVICE)
            self.embedding.weight.copy_(eye)

    def forward(self, noisy_tokens: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Return token logits and record forwarded keyword arguments."""
        self.recorded_kwargs.append(dict(kwargs))
        return self.embedding(noisy_tokens)


class _RecordingEnergyModel(EnergyModel):
    """Trainable mock energy model recording conditioned scoring arguments."""

    def __init__(self, vocab_size: int = VOCAB_SIZE) -> None:
        super().__init__()
        self.token_weights = nn.Parameter(
            torch.linspace(0.1, 1.0, vocab_size, dtype=torch.float32, device=CPU_DEVICE)
        )
        self.recorded_masks: List[torch.Tensor] = []

    def score_conditioned(
        self,
        noisy_tokens: torch.Tensor,
        candidate_tokens: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute a differentiable masked mean score over candidate tokens."""
        del noisy_tokens
        self.recorded_masks.append(attention_mask.detach().clone())
        gathered = self.token_weights[candidate_tokens]
        mask_float = attention_mask.type_as(gathered)
        denom = mask_float.sum(dim=-1, keepdim=True).clamp_min(1.0)
        return (gathered * mask_float).sum(dim=-1, keepdim=True) / denom


class _DeterministicBMSampler:
    """Mock BoltzmannMachine sampler returning fixed +/-1 spin rows."""

    def __init__(self, hidden_rows: np.ndarray) -> None:
        self._hidden_rows = np.array(hidden_rows, dtype=np.float64, copy=True)
        self.call_count = 0

    def solve(self, ising_mat: np.ndarray) -> np.ndarray:
        """Return configured spin rows matching ``ising_mat`` size."""
        self.call_count += 1
        expected_width = ising_mat.shape[0]
        if self._hidden_rows.shape[1] != expected_width:
            raise ValueError("configured rows do not match ising_mat width")
        return np.array(self._hidden_rows, copy=True)

    def reset_calls(self) -> None:
        """Reset the invocation counter to zero."""
        self.call_count = 0


def _make_token_spec() -> SequenceTokenSpec:
    """Return a standard small-vocab SequenceTokenSpec for pure-CPU tests."""
    return SequenceTokenSpec(
        mask_id=4,
        pad_id=0,
        bos_id=1,
        eos_id=2,
        x_id=3,
    )


def _make_qdiffusion(
    *,
    config: Optional[QDiffusionConfig] = None,
    freeze_proposal: bool = True,
) -> Tuple[QDiffusion, _ToyProposalModel, _RecordingEnergyModel]:
    """Build a pure-CPU QDiffusion instance with toy proposal and energy models."""
    proposal = _ToyProposalModel(vocab_size=VOCAB_SIZE)
    energy = _RecordingEnergyModel(vocab_size=VOCAB_SIZE)
    model = QDiffusion(
        proposal_model=proposal,
        energy_model=energy,
        token_spec=_make_token_spec(),
        config=config,
        dtype=torch.float32,
        device=CPU_DEVICE,
        freeze_proposal=freeze_proposal,
    )
    return model, proposal, energy


def test_token_spec_immutability_and_config_defaults() -> None:
    """SequenceTokenSpec is frozen and QDiffusionConfig exposes documented defaults."""
    spec = _make_token_spec()
    assert (spec.mask_id, spec.pad_id, spec.bos_id, spec.eos_id, spec.x_id) == (4, 0, 1, 2, 3)
    with pytest.raises(FrozenInstanceError):
        setattr(spec, "mask_id", 9)

    cfg = QDiffusionConfig()
    assert cfg.num_diffusion_timesteps == 500
    assert cfg.use_coupled_sampling is False
    assert cfg.num_candidates == 1
    assert cfg.energy_temperature == 1.0


def test_energy_model_base_guards_discretization_and_bm_scoring() -> None:
    """Base EnergyModel enforces guards, sigmoid discretization, and BM mean scoring."""
    base_model = EnergyModel()
    dummy_tokens = torch.tensor([[1, 5, 2]], dtype=torch.long, device=CPU_DEVICE)
    dummy_mask = torch.ones_like(dummy_tokens, dtype=torch.bool)

    with pytest.raises(NotImplementedError):
        base_model.score_conditioned(dummy_tokens, dummy_tokens, dummy_mask)
    with pytest.raises(NotImplementedError):
        base_model(dummy_tokens, dummy_tokens, dummy_mask)

    logits = torch.tensor([[-2.0, 0.0, 2.0]], dtype=torch.float32, device=CPU_DEVICE)
    discretized = base_model.discretize_visible_state(logits)
    assert torch.allclose(discretized, torch.sigmoid(logits), atol=1e-7)
    assert bool((discretized > 0.0).all() and (discretized < 1.0).all())

    with pytest.raises(RuntimeError, match="bm_num_visible"):
        base_model.sample_hidden_state(discretized)
    with pytest.raises(RuntimeError, match="bm_num_visible"):
        base_model.score_visible_logits(logits)

    # BM-backed EnergyModel with 2 visible and 2 hidden spins (auxiliary spin last -> width 3).
    sampler = _DeterministicBMSampler(
        hidden_rows=np.array([[1.0, -1.0, 1.0], [-1.0, 1.0, 1.0]], dtype=np.float64)
    )
    bm_energy_model = EnergyModel(bm_num_visible=2, bm_num_hidden=2, sampler=sampler)
    vis_logits = torch.tensor([[0.5, -0.5], [-1.0, 1.0]], dtype=torch.float32, device=CPU_DEVICE)
    scores = bm_energy_model.score_visible_logits(vis_logits)

    assert scores.shape == (2, 1)
    assert sampler.call_count == 2
    assert torch.isfinite(scores).all()

    stats = bm_energy_model.get_last_stats()
    assert float(stats["sampling_mode"].item()) == 1.0
    assert 0.0 <= float(stats["visible_on_ratio"].item()) <= 1.0
    assert 0.0 <= float(stats["hidden_on_ratio"].item()) <= 1.0

    # Mutating returned stats copy does not affect subsequent get_last_stats() calls.
    stats["extra_key"] = torch.tensor(99.0, device=CPU_DEVICE)
    assert "extra_key" not in bm_energy_model.get_last_stats()


def test_freeze_proposal_and_forward_proposal_alias() -> None:
    """freeze_proposal isolates proposal grads; forward and proposal forward kwargs."""
    frozen_model, frozen_prop, frozen_energy = _make_qdiffusion(freeze_proposal=True)
    assert not frozen_prop.training
    assert all(not param.requires_grad for param in frozen_prop.parameters())
    assert all(param.requires_grad for param in frozen_energy.parameters())

    unfrozen_model, unfrozen_prop, _ = _make_qdiffusion(freeze_proposal=False)
    assert all(param.requires_grad for param in unfrozen_prop.parameters())
    assert unfrozen_model.device == CPU_DEVICE

    noisy = torch.tensor([[1, 4, 5, 2]], dtype=torch.long, device=CPU_DEVICE)
    out_forward = frozen_model.forward(noisy, custom_flag=True)
    out_proposal = frozen_model.proposal(noisy, custom_flag=False)
    assert torch.equal(out_forward, out_proposal)
    assert frozen_prop.recorded_kwargs == [{"custom_flag": True}, {"custom_flag": False}]


def test_energy_default_and_explicit_attention_mask() -> None:
    """energy() builds candidate_tokens != pad_id mask by default or forwards explicit mask."""
    model, _, energy_model = _make_qdiffusion()
    noisy = torch.tensor([[1, 4, 4, 2, 0]], dtype=torch.long, device=CPU_DEVICE)
    candidate = torch.tensor([[1, 6, 7, 2, 0]], dtype=torch.long, device=CPU_DEVICE)

    score_default = model.energy(noisy, candidate)
    assert score_default.shape == (1, 1)
    expected_default_mask = torch.tensor([[True, True, True, True, False]], device=CPU_DEVICE)
    assert torch.equal(energy_model.recorded_masks[-1], expected_default_mask)

    explicit_mask = torch.tensor([[False, True, True, False, False]], device=CPU_DEVICE)
    score_explicit = model.energy(noisy, candidate, attention_mask=explicit_mask)
    assert score_explicit.shape == (1, 1)
    assert torch.equal(energy_model.recorded_masks[-1], explicit_mask)


def test_non_special_symbol_mask_excludes_special_and_partial_positions() -> None:
    """get_non_special_symbol_mask excludes pad/bos/eos and True partial_masks."""
    model, _, _ = _make_qdiffusion()
    tokens = torch.tensor([[1, 4, 6, 7, 2, 0]], dtype=torch.long, device=CPU_DEVICE)
    partial = torch.tensor([[False, False, True, False, False, False]], device=CPU_DEVICE)

    base_mask = model.get_non_special_symbol_mask(tokens)
    expected_base = torch.tensor([[False, True, True, True, False, False]], device=CPU_DEVICE)
    assert torch.equal(base_mask, expected_base)

    masked = model.get_non_special_symbol_mask(tokens, partial_masks=partial)
    expected_masked = torch.tensor([[False, True, False, True, False, False]], device=CPU_DEVICE)
    assert torch.equal(masked, expected_masked)


def test_objective_uncoupled_and_coupled_algebra_and_gradients() -> None:
    """objective matches softplus(pos)+softplus(-neg), detaches logits, and flows EBM grads."""
    targets = torch.tensor(
        [[1, 5, 6, 7, 2, 0], [1, 8, 9, 5, 2, 0]],
        dtype=torch.long,
        device=CPU_DEVICE,
    )

    for coupled, expected_batch in ((False, 2), (True, 4)):
        cfg = QDiffusionConfig(
            num_diffusion_timesteps=8,
            use_coupled_sampling=coupled,
            num_candidates=2,
            proposal_temperature=0.5,
        )
        model, _, energy_model = _make_qdiffusion(config=cfg, freeze_proposal=True)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(303)
            out_a = model.objective({"targets": targets}, weighting="constant")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(303)
            out_b = model.objective({"targets": targets}, weighting="constant")

        assert out_a["targets"].shape == (expected_batch, 6)
        assert out_a["logits"].shape == (expected_batch, 6, VOCAB_SIZE)
        assert out_a["loss_mask"].shape == (expected_batch, 6)
        assert out_a["energy_objective"].shape == (expected_batch, 1)
        assert not out_a["logits"].requires_grad
        assert torch.allclose(out_a["energy_objective"], out_b["energy_objective"], atol=1e-6)
        assert bool((out_a["energy_objective"] > 0.0).all())
        assert torch.equal(
            out_a["weight"],
            torch.ones((expected_batch, 1), dtype=torch.float32, device=CPU_DEVICE),
        )

        energy_model.zero_grad()
        out_a["energy_objective"].mean().backward()
        assert energy_model.token_weights.grad is not None
        assert torch.isfinite(energy_model.token_weights.grad).all()


def test_initialize_state_step_and_generate_preserve_special_and_fixed_tokens() -> None:
    """initialize_state, step, and generate preserve bos/eos/pad and partial_masks."""
    cfg = QDiffusionConfig(
        num_diffusion_timesteps=6,
        num_candidates=2,
        proposal_temperature=0.0,
        disable_resample=True,
    )
    model, _, _ = _make_qdiffusion(config=cfg)
    input_tokens = torch.tensor([[1, 5, 6, 7, 8, 2, 0]], dtype=torch.long, device=CPU_DEVICE)
    partial_masks = torch.tensor(
        [[False, True, False, False, False, False, False]],
        dtype=torch.bool,
        device=CPU_DEVICE,
    )

    init_state = model.initialize_state(
        input_tokens=input_tokens,
        partial_masks=partial_masks,
        max_steps=3,
        temperature=1.0,
    )
    assert init_state["step"] == 0
    assert init_state["max_steps"] == 3
    assert len(init_state["history"]) == 1
    expected_init = torch.tensor([[1, 5, 4, 4, 4, 2, 0]], dtype=torch.long, device=CPU_DEVICE)
    assert torch.equal(init_state["output_tokens"], expected_init)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(404)
        step1_state = model.step(init_state)

    assert init_state["step"] == 0
    assert step1_state["step"] == 1
    assert int(step1_state["output_tokens"][0, 0].item()) == 1
    assert int(step1_state["output_tokens"][0, 1].item()) == 5
    assert int(step1_state["output_tokens"][0, 5].item()) == 2
    assert int(step1_state["output_tokens"][0, 6].item()) == 0

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(505)
        gen_tokens = model.generate(
            input_tokens,
            max_steps=3,
            partial_masks=partial_masks,
            return_state=False,
        )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(505)
        gen_state = model.generate(
            input_tokens,
            max_steps=3,
            partial_masks=partial_masks,
            return_state=True,
        )

    assert isinstance(gen_tokens, torch.Tensor)
    assert isinstance(gen_state, dict)
    assert gen_state["step"] == 3
    assert torch.equal(gen_tokens, gen_state["output_tokens"])
    assert int(gen_tokens[0, 0].item()) == 1
    assert int(gen_tokens[0, 1].item()) == 5
    assert int(gen_tokens[0, 5].item()) == 2
    assert int(gen_tokens[0, 6].item()) == 0
