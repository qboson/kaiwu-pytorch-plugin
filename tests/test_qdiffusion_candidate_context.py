"""Candidate scoring must respect sequence structure and fixed context."""

import pytest
import torch
from torch import nn

from kaiwu.torch_plugin.qdiffusion import (
    EnergyModel,
    QDiffusion,
    QDiffusionConfig,
    SequenceTokenSpec,
)


class ConstantProposal(nn.Module):
    """Prefer one ordinary token while recording proposal conditioning inputs."""

    def __init__(self, preferred_token=5):
        super().__init__()
        logits = torch.full((8,), -100.0)
        logits[5] = 100.0
        logits[preferred_token] = 200.0
        self.register_buffer("logits", logits)
        self.inputs = []

    def forward(self, tokens):
        self.inputs.append(tokens.detach().clone())
        return self.logits.expand(*tokens.shape, -1)


class RecordingEnergy(EnergyModel):
    """A differentiable energy oracle whose padding is controlled by attention."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.02, dtype=torch.float64))
        self.calls = []

    def score_conditioned(self, noisy_tokens, candidate_tokens, attention_mask):
        self.calls.append((
            noisy_tokens.detach().clone(),
            candidate_tokens.detach().clone(),
            attention_mask.detach().clone(),
        ))
        return (candidate_tokens * attention_mask).to(self.weight.dtype).sum(
            -1, keepdim=True
        ) * self.weight


def make_generator(**config_kwargs):
    """Build a CPU generator without a tokenizer, checkpoint, or solver."""
    proposal = ConstantProposal()
    energy = RecordingEnergy()
    generator = QDiffusion(
        proposal,
        energy,
        SequenceTokenSpec(mask_id=3, pad_id=0, bos_id=1, eos_id=2, x_id=4),
        QDiffusionConfig(disable_resample=True, **config_kwargs),
    )
    return generator, proposal, energy


@pytest.mark.parametrize("weighting", ["quadratic", []])
def test_objective_rejects_unknown_weighting_before_sampling(weighting):
    generator, proposal, energy = make_generator()
    targets = torch.tensor([[1, 6, 2, 0]])
    rng_state = torch.random.get_rng_state()

    with pytest.raises(ValueError, match="weighting.*constant.*linear"):
        generator.objective({"targets": targets}, weighting=weighting)

    torch.testing.assert_close(torch.random.get_rng_state(), rng_state)
    assert not proposal.inputs
    assert not energy.calls


@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"),
)])
def test_decode_temperature_overrides_config_for_generate_and_step(device):
    generator, proposal, _ = make_generator(proposal_noise_scale=0.0)
    generator.to(device)
    proposal.logits[6] = 199.0
    targets = torch.tensor([[1, 6, 2, 0]], device=device).repeat(32, 1)
    devices = [torch.cuda.current_device()] if device == "cuda" else []
    seed = torch.cuda.manual_seed if devices else torch.default_generator.manual_seed

    with torch.random.fork_rng(devices=devices):
        seed(19)
        greedy = generator.generate(targets, max_steps=1)
        seed(19)
        sampled = generator.generate(targets, max_steps=1, temperature=5.0)
        seed(19)
        decoded = generator.step(
            generator.initialize_state(targets, max_steps=1, temperature=5.0)
        )["output_tokens"]

        generator.config.proposal_temperature = 5.0
        seed(19)
        configured = generator.generate(targets, max_steps=1)
        seed(19)
        greedy_override = generator.generate(targets, max_steps=1, temperature=0.0)

    assert greedy[:, 1].eq(5).all()
    assert sampled[:, 1].eq(6).any()
    torch.testing.assert_close(sampled[:, [0, 2, 3]], targets[:, [0, 2, 3]])
    torch.testing.assert_close(sampled, decoded)
    torch.testing.assert_close(sampled, configured)
    torch.testing.assert_close(greedy, greedy_override)


@pytest.mark.parametrize("temperature", [-1.0, float("inf"), float("nan"), "warm"])
def test_generate_rejects_invalid_decode_temperature(temperature):
    generator, proposal, energy = make_generator()
    targets = torch.tensor([[1, 6, 2, 0]])

    with pytest.raises(ValueError, match="temperature.*finite.*non-negative"):
        generator.generate(targets, max_steps=0, temperature=temperature)

    assert not proposal.inputs
    assert not energy.calls


@pytest.mark.parametrize("coupled", [False, True])
@pytest.mark.parametrize("num_candidates", [1, 3])
def test_objective_scores_structurally_valid_negatives_and_gradients(coupled, num_candidates):
    """Negative energies use the same BOS/EOS/PAD layout as the targets."""
    generator, proposal, energy = make_generator(
        use_coupled_sampling=coupled, num_candidates=num_candidates
    )
    targets = torch.tensor([[1, 6, 2, 0, 0], [1, 7, 6, 2, 0]])
    torch.manual_seed(7)

    outputs = generator.objective({"targets": targets})
    outputs["energy_objective"].mean().backward()

    expanded_targets = targets.repeat(2 if coupled else 1, 1)
    expected_negatives = torch.tensor([[1, 5, 2, 0, 0], [1, 5, 5, 2, 0]]).repeat(
        2 if coupled else 1, 1
    )
    scored_negatives = energy.calls[1][1]
    expected_flat = expected_negatives.repeat_interleave(num_candidates, dim=0)
    torch.testing.assert_close(scored_negatives, expected_flat)
    torch.testing.assert_close(energy.calls[1][2], expected_flat.ne(0))
    torch.testing.assert_close(
        outputs["logits"], proposal.logits.expand(*expanded_targets.shape, -1)
    )
    positive_sums = expanded_targets.sum(-1).to(torch.float64)
    negative_sums = expected_negatives.sum(-1).to(torch.float64)
    expected_gradient = (
        positive_sums * torch.sigmoid(0.02 * positive_sums)
        - negative_sums * torch.sigmoid(-0.02 * negative_sums)
    ).mean()
    torch.testing.assert_close(energy.weight.grad, expected_gradient)


def test_objective_pairs_flat_energy_scores_per_observation(monkeypatch):
    """An independent per-observation weight must only scale that row's energy."""
    generator, _, energy = make_generator(
        use_coupled_sampling=False, num_candidates=2,
        proposal_temperature=0, proposal_noise_scale=0,
    )
    column_scorer = energy.score_conditioned

    def flat_scorer(**kwargs):
        return column_scorer(**kwargs).squeeze(-1)

    monkeypatch.setattr(energy, "score_conditioned", flat_scorer)
    targets = torch.tensor([[1, 5, 2, 0, 0], [1, 6, 7, 2, 0], [1, 7, 6, 7, 2]])
    objective = generator.objective({"targets": targets})["energy_objective"]

    # ConstantProposal chooses 5 at every editable position. The positive and
    # negative energy on each row is its token sum times the scorer's weight.
    positive = energy.weight.new_tensor([8, 16, 23])
    negative = energy.weight.new_tensor([8, 13, 18])
    expected = torch.nn.functional.softplus(positive * energy.weight)
    expected = expected + torch.nn.functional.softplus(-negative * energy.weight)
    torch.testing.assert_close(objective, expected[:, None])
    weights = energy.weight.new_tensor([0.1, 0.2, 0.7])
    actual_grad, = torch.autograd.grad((objective[:, 0] * weights).sum(), energy.weight)
    expected_grad, = torch.autograd.grad((expected * weights).sum(), energy.weight)
    torch.testing.assert_close(actual_grad, expected_grad)


@pytest.mark.parametrize("scores", [
    torch.tensor(3.0), torch.arange(6.0)[::2], torch.arange(3.0).reshape(3, 1, 1),
])
def test_energy_normalizes_one_scalar_per_candidate(monkeypatch, scores):
    generator, _, energy = make_generator()
    monkeypatch.setattr(energy, "score_conditioned", lambda **_kwargs: scores)
    tokens = torch.zeros(scores.numel(), 2, dtype=torch.long)
    torch.testing.assert_close(generator.energy(tokens, tokens), scores.reshape(-1, 1))


@pytest.mark.parametrize("scores", [None, True, torch.zeros(3), torch.zeros(4, 2), torch.zeros(2, 2)])
def test_energy_rejects_invalid_scores(monkeypatch, scores):
    generator, _, energy = make_generator()
    monkeypatch.setattr(energy, "score_conditioned", lambda **_kwargs: scores)
    tokens = torch.zeros(4, 2, dtype=torch.long)
    with pytest.raises(ValueError, match="one scalar energy per candidate"):
        generator.energy(tokens, tokens)


@pytest.mark.parametrize("coupled", [False, True])
def test_objective_energy_and_gradient_are_invariant_to_extra_padding(coupled):
    """Batch padding cannot supply an energy discriminator's negative signal."""
    results = []
    for extra_padding in (0, 4):
        generator, _, energy = make_generator(use_coupled_sampling=coupled, num_candidates=2)
        targets = torch.tensor([[1, 6, 2, 0] + [0] * extra_padding])
        torch.manual_seed(13)
        outputs = generator.objective({"targets": targets})
        outputs["energy_objective"].mean().backward()
        results.append((outputs["energy_objective"], energy.weight.grad))

    torch.testing.assert_close(results[0][0], results[1][0])
    torch.testing.assert_close(results[0][1], results[1][1])


@pytest.mark.parametrize("preferred_special", [0, 1, 2, 3, 4])
def test_objective_excludes_special_proposals_only_from_editable_positions(preferred_special):
    """Raw logits stay available while editable negative tokens stay ordinary."""
    generator, _, energy = make_generator(num_candidates=2)
    generator.proposal_model = ConstantProposal(preferred_token=preferred_special)
    targets = torch.tensor([[1, 6, 2, 0]])
    torch.manual_seed(19)

    outputs = generator.objective({"targets": targets})

    torch.testing.assert_close(
        energy.calls[1][1], torch.tensor([[1, 5, 2, 0], [1, 5, 2, 0]])
    )
    assert outputs["logits"][..., preferred_special].eq(200.0).all()


@pytest.mark.parametrize("partial_fixed", [False, True])
def test_generate_reranks_reconstructions_that_preserve_fixed_context(monkeypatch, partial_fixed):
    """Candidate preference follows the sequence that generation actually emits."""
    generator, _, energy = make_generator(num_candidates=2, energy_temperature=1e-6)
    targets = torch.tensor([[1, 7, 5, 2, 0]]) if partial_fixed else torch.tensor([[1, 5, 2, 0, 0]])
    partial_masks = torch.tensor([[False, True, False, False, False]]) if partial_fixed else None
    candidates = torch.tensor([[[6, 6, 5, 6, 6], [5, 5, 6, 5, 5]]]) if partial_fixed else torch.tensor(
        [[[6, 5, 6, 6, 6], [5, 6, 5, 5, 5]]]
    )
    original_candidates = candidates.clone()
    monkeypatch.setattr(
        generator, "_sample_candidates",
        lambda logits, count: (candidates, torch.zeros_like(candidates, dtype=logits.dtype)),
    )

    generated = generator.generate(targets, partial_masks=partial_masks, max_steps=1)

    torch.testing.assert_close(generated, targets)
    expected_scored = torch.cat((targets, targets.clone()), dim=0)
    expected_scored[1, 2 if partial_fixed else 1] = 6
    torch.testing.assert_close(energy.calls[0][1], expected_scored)
    torch.testing.assert_close(energy.calls[0][2], expected_scored.ne(0))
    torch.testing.assert_close(candidates, original_candidates)


def test_generate_scoring_handles_uneven_padded_batches():
    """Each flattened candidate retains the originating sample's padding mask."""
    generator, _, energy = make_generator(num_candidates=3)
    targets = torch.tensor([[1, 5, 2, 0, 0], [1, 5, 5, 2, 0]])
    torch.manual_seed(23)

    generated = generator.generate(targets, max_steps=1)

    torch.testing.assert_close(generated, targets)
    expected_candidates = targets.repeat_interleave(3, dim=0)
    torch.testing.assert_close(energy.calls[0][1], expected_candidates)
    torch.testing.assert_close(energy.calls[0][2], expected_candidates.ne(0))
    implicit_energy = generator.energy(energy.calls[0][0], expected_candidates)
    explicit_energy = generator.energy(
        energy.calls[0][0], expected_candidates, expected_candidates.ne(0)
    )
    torch.testing.assert_close(implicit_energy, explicit_energy)


def test_repetition_resampling_keeps_fixed_proposal_context(monkeypatch):
    """Resampling must retain structural tokens and fixed repeated ordinary tokens."""
    generator, proposal, energy = make_generator(num_candidates=1, resample_ratio=0.25)
    generator.config.disable_resample = False
    targets = torch.tensor([[1, 6, 6, 5, 5, 2, 0, 0, 0, 0]])
    partial_masks = torch.tensor([[False, True, True, False, False, False, False, False, False, False]])
    candidates = torch.full((1, 1, targets.size(1)), 6)
    scores = torch.zeros_like(candidates, dtype=torch.float32)
    monkeypatch.setattr(generator, "_sample_candidates", lambda logits, count: (candidates, scores))

    generated = generator.generate(targets, max_steps=1, partial_masks=partial_masks)

    torch.testing.assert_close(generated, targets)
    assert len(proposal.inputs) == 2
    expected_resample_input = targets.clone()
    expected_resample_input[:, 3:5] = 3
    torch.testing.assert_close(proposal.inputs[1], expected_resample_input)
    expected_scored = targets.clone()
    expected_scored[:, 3:5] = 6
    torch.testing.assert_close(energy.calls[0][1], expected_scored)


def test_padding_only_repetition_does_not_trigger_resampling():
    """A repeated fixed PAD suffix is not editable repetition collapse."""
    generator, proposal, _ = make_generator(num_candidates=1, resample_ratio=0.25)
    generator.config.disable_resample = False
    targets = torch.tensor([[1, 5, 2, 0, 0, 0, 0, 0]])
    torch.manual_seed(29)

    generated = generator.generate(targets, max_steps=1)

    torch.testing.assert_close(generated, targets)
    assert len(proposal.inputs) == 1


@pytest.mark.parametrize("ordinary_fixed", [False, True])
def test_generate_all_fixed_sequences_score_unchanged_context(ordinary_fixed):
    """An empty editable region has no sampled content or repetition to replace."""
    generator, proposal, energy = make_generator(num_candidates=2)
    generator.config.disable_resample = False
    targets = torch.tensor([[1, 5, 5, 2, 0]]) if ordinary_fixed else torch.tensor([[1, 2, 0, 0, 0]])
    partial_masks = torch.ones_like(targets, dtype=torch.bool) if ordinary_fixed else None

    generated = generator.generate(targets, max_steps=1, partial_masks=partial_masks)

    torch.testing.assert_close(generated, targets)
    torch.testing.assert_close(energy.calls[0][1], targets.repeat_interleave(2, dim=0))
    assert len(proposal.inputs) == 1
