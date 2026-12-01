"""Temperature scaling must not overflow otherwise finite proposal logits."""

import pytest
import torch
from torch import nn

from kaiwu.torch_plugin import _qdiffusion_sampling as sampling
from kaiwu.torch_plugin.qdiffusion import (
    EnergyModel, QDiffusion, QDiffusionConfig, SequenceTokenSpec,
)


@pytest.fixture(autouse=True)
def preserve_random_state():
    with torch.random.fork_rng():
        torch.manual_seed(47)
        yield


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("values", [(40000.0, 40032.0), (-40000.0, -40032.0), (0.5, 1.0)])
def test_positive_temperature_uses_float32_scores_and_gradients(dtype, values):
    logits = torch.tensor([[*values, -torch.inf]], dtype=dtype, requires_grad=True)

    tokens, scores = sampling.sample_from_categorical(logits, temperature=0.5)

    reference = logits.detach().float().requires_grad_()
    expected = torch.distributions.Categorical(logits=reference / 0.5).log_prob(tokens)
    assert scores.dtype == torch.float32
    assert tokens.ne(2).all()
    assert torch.isfinite(scores).all()
    torch.testing.assert_close(scores, expected, rtol=0, atol=0)
    scores.sum().backward()
    expected.sum().backward()
    assert torch.isfinite(logits.grad).all()
    torch.testing.assert_close(logits.grad, reference.grad.to(dtype), rtol=0, atol=0)


@pytest.mark.parametrize("multiple", [False, True])
def test_noisy_candidate_helpers_share_safe_temperature_scaling(monkeypatch, multiple):
    # Keep the noise finite so this regression specifically targets the division.
    monkeypatch.setattr(sampling.torch, "rand_like", lambda value: torch.full_like(value, 0.5))
    logits = torch.tensor([40000.0, 40032.0, -torch.inf], dtype=torch.float16).expand(2, 3, 3)
    if multiple:
        tokens, scores = sampling.stochastic_sample_from_categorical_n(
            logits, temperature=0.5, n=4,
        )
        assert tokens.shape == (4, 2, 3)
    else:
        tokens, scores = sampling.stochastic_sample_from_categorical(logits, temperature=0.5)
        assert tokens.shape == (2, 3)
    assert tokens.eq(1).all()
    assert scores.dtype == torch.float32
    assert torch.isfinite(scores).all()


@pytest.mark.parametrize(
    "dtype,temperature",
    [(torch.float32, 0.5), (torch.float64, 0.5),
     (torch.float16, 0.0), (torch.bfloat16, 0.0),
     (torch.float32, 0.0), (torch.float64, 0.0)],
)
def test_existing_precision_paths_preserve_tokens_scores_gradients_and_rng(dtype, temperature):
    logits = torch.tensor([[0.25, 0.5, 1.0]], dtype=dtype, requires_grad=True)
    state = torch.get_rng_state()

    tokens, scores = sampling.sample_from_categorical(logits, temperature)
    after = torch.get_rng_state()

    torch.set_rng_state(state)
    reference = logits.detach().clone().requires_grad_()
    if temperature:
        distribution = torch.distributions.Categorical(logits=reference / temperature)
        expected_tokens = distribution.sample()
        expected_scores = distribution.log_prob(expected_tokens)
    else:
        expected_scores, expected_tokens = reference.log_softmax(-1).max(-1)
    torch.testing.assert_close(tokens, expected_tokens, rtol=0, atol=0)
    torch.testing.assert_close(scores, expected_scores, rtol=0, atol=0)
    assert scores.dtype == dtype
    assert torch.equal(torch.get_rng_state(), after)
    scores.sum().backward()
    expected_scores.sum().backward()
    torch.testing.assert_close(logits.grad, reference.grad, rtol=0, atol=0)


@pytest.mark.parametrize("values", [(-torch.inf, -torch.inf), (torch.nan, 1.0),
                                    (torch.inf, 1.0)])
def test_invalid_categorical_rows_still_raise(values):
    with pytest.raises(ValueError):
        sampling.sample_from_categorical(torch.tensor([values], dtype=torch.float16), 0.5)


def test_public_objective_accepts_large_finite_half_precision_proposal_logits():
    class Proposal(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("values", torch.tensor(
                [0.0, 0.0, 0.0, 0.0, 40000.0, 40032.0], dtype=torch.float16,
            ))

        def forward(self, tokens):
            return self.values.expand(*tokens.shape, 6)

    class Energy(EnergyModel):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(0.01))

        def score_conditioned(self, noisy_tokens, candidate_tokens, attention_mask=None):
            return self.weight * candidate_tokens.float().mean(-1, keepdim=True)

    model = QDiffusion(
        Proposal(), Energy(), SequenceTokenSpec(mask_id=3, pad_id=0, bos_id=1, eos_id=2),
        QDiffusionConfig(num_candidates=1, proposal_temperature=0.5,
                         proposal_noise_scale=1.0, disable_resample=True),
    )
    targets = torch.tensor([[1, 4, 5, 2]])

    result = model.objective({"targets": targets})

    assert result["logits"].dtype == torch.float16
    assert torch.isfinite(result["energy_objective"]).all()
    result["energy_objective"].mean().backward()
    assert torch.isfinite(model.energy_model.weight.grad)
    torch.testing.assert_close(model.generate(targets, max_steps=1),
                               torch.tensor([[1, 5, 5, 2]]))
