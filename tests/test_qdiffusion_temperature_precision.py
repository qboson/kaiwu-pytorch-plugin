"""Check temperature scaling and normalization of low-precision proposal logits."""

import math

import pytest
import torch
from torch import nn

from kaiwu.torch_plugin.quantum_ai import _qdiffusion_sampling as sampling
from kaiwu.torch_plugin.quantum_ai.qdiffusion import (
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
    expected = (reference / 0.5).log_softmax(-1).gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
    assert scores.dtype == torch.float32
    assert tokens.ne(2).all()
    assert torch.isfinite(scores).all()
    torch.testing.assert_close(scores, expected, rtol=0, atol=0)
    scores.sum().backward()
    expected.sum().backward()
    assert torch.isfinite(logits.grad).all()
    torch.testing.assert_close(logits.grad, reference.grad.to(dtype), rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("offset,temperature", [(16.0, 0.01), (10000.0, 0.001)])
def test_equal_logits_preserve_log_probability_and_gradient_after_a_common_shift(
    dtype, offset, temperature,
):
    logits = torch.tensor([[shift, shift, -torch.inf] for shift in (-offset, 0.0, offset)],
                          dtype=dtype, requires_grad=True)

    tokens, scores = sampling.sample_from_categorical(logits, temperature)

    assert tokens.ne(2).all()
    torch.testing.assert_close(scores, torch.full((3,), -math.log(2)), rtol=0, atol=1e-7)
    scores.sum().backward()
    # The derivative is (one_hot(token) - probability) / temperature.
    expected = torch.full_like(logits, -0.5 / temperature)
    expected[:, 2] = 0
    expected.scatter_(1, tokens.unsqueeze(1), 0.5 / temperature)
    torch.testing.assert_close(logits.grad, expected, rtol=0, atol=0)


def test_high_temperature_preserves_opposite_bfloat16_extremes():
    # Subtracting in FP32 before dividing would turn the smaller logit into -inf.
    limit = torch.finfo(torch.bfloat16).max
    logits = torch.tensor([[limit, -limit]], dtype=torch.bfloat16)
    tokens, scores = sampling.sample_from_categorical(logits, temperature=limit)
    expected = torch.tensor([1., -1.]).log_softmax(dim=0)
    torch.testing.assert_close(scores, expected[tokens])


@pytest.fixture
def fixed_uniforms(monkeypatch):
    # Hold the corruption and Gumbel uniforms fixed without replacing categorical draws.
    monkeypatch.setattr(torch, "rand_like",
                        lambda value, **kwargs: torch.full_like(value, 0.5, **kwargs))


@pytest.mark.usefixtures("fixed_uniforms")
@pytest.mark.parametrize("multiple", [False, True])
def test_noisy_candidate_helpers_share_safe_temperature_scaling(multiple):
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


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("values", [(-torch.inf, -torch.inf), (torch.nan, 1.0),
                                    (torch.inf, 1.0)])
def test_invalid_categorical_rows_still_raise(values, dtype):
    with pytest.raises(ValueError):
        sampling.sample_from_categorical(torch.tensor([values], dtype=dtype), 0.5)


def make_model(values, dtype, temperature, noise_scale, num_candidates=1):
    class Proposal(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("values", torch.tensor(
                [0.0, 0.0, 0.0, 0.0, *values], dtype=dtype,
            ))

        def forward(self, tokens):
            return self.values.expand(*tokens.shape, 6)

    class Energy(EnergyModel):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(0.01))

        def score_conditioned(self, noisy_tokens, candidate_tokens, attention_mask=None):
            return self.weight * candidate_tokens.float().mean(-1, keepdim=True)

    return QDiffusion(
        Proposal(), Energy(), SequenceTokenSpec(mask_id=3, pad_id=0, bos_id=1, eos_id=2),
        QDiffusionConfig(num_candidates=num_candidates, proposal_temperature=temperature,
                         proposal_noise_scale=noise_scale, disable_resample=True),
    )


@pytest.mark.parametrize("values,temperature,noise_scale", [
    ((40000.0, 40032.0), 0.5, 1.0),
    ((8.0, 9.0), 0.0001, 0.0),
])
def test_public_objective_accepts_finite_half_precision_logits(values, temperature, noise_scale):
    model = make_model(values, torch.float16, temperature, noise_scale)
    targets = torch.tensor([[1, 4, 5, 2]])

    result = model.objective({"targets": targets})

    expected_tokens = torch.tensor([[1, 5, 5, 2]])
    expected_energy = 0.01 * expected_tokens.float().mean()
    torch.testing.assert_close(result["negative_energy_mean"], expected_energy)
    assert result["logits"].dtype == torch.float16
    assert torch.isfinite(result["energy_objective"]).all()
    result["energy_objective"].mean().backward()
    assert torch.isfinite(model.energy_model.weight.grad)
    torch.testing.assert_close(model.generate(targets, max_steps=1), expected_tokens)


@pytest.mark.usefixtures("fixed_uniforms")
def test_public_objective_is_invariant_to_extreme_bfloat16_offset():
    targets = torch.tensor([[1, 4, 5, 2]])

    def objective(offset):
        model = make_model((offset, offset), torch.bfloat16, 0.5, noise_scale=0, num_candidates=3)
        result = model.objective({"targets": targets})
        assert result["logits"].dtype == torch.bfloat16
        loss = result["energy_objective"].mean()
        loss.backward()
        return torch.stack((result["negative_energy_mean"], loss, model.energy_model.weight.grad))

    with torch.random.fork_rng():
        reference = objective(0.0)
    actual = objective(torch.finfo(torch.bfloat16).max)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)


@pytest.mark.usefixtures("fixed_uniforms")
@pytest.mark.parametrize("dtype,values,temperature", [
    (torch.float16, (15.015625, 15.0234375), 1 / 96),
    (torch.bfloat16, (15.125, 15.1875), 1 / 12),
])
def test_finite_logit_gap_preserves_training_and_generation(dtype, values, temperature):
    # The scaled logits differ by 0.75 in FP32 but round to a tie in the proposal dtype.
    targets = torch.tensor([[1, 4, 4, 4, 2, 0], [1, 4, 4, 4, 4, 2]])

    def train_and_generate(proposal_dtype):
        model = make_model(values, proposal_dtype, temperature, noise_scale=0, num_candidates=3)
        optimizer = torch.optim.SGD(model.energy_model.parameters(), lr=0.1)
        weight = model.energy_model.weight
        initial_weight = weight.detach().clone()
        updates = []
        for _ in range(3):
            optimizer.zero_grad()
            result = model.objective({"targets": targets})
            loss = result["energy_objective"].mean()
            loss.backward()
            optimizer.step()
            updates.append(torch.stack((loss.detach(), weight.grad, weight.detach())))
        assert not torch.equal(weight, initial_weight)
        state = model.generate(targets, max_steps=3, return_state=True)
        return torch.stack(updates), state

    with torch.random.fork_rng():
        reference, expected = train_and_generate(torch.float32)
    updates, state = train_and_generate(dtype)
    assert torch.isfinite(updates).all()
    torch.testing.assert_close(updates, reference, rtol=0, atol=0)
    # Decoding already converts proposals to FP32 before sampling.
    assert state["step"] == 3
    assert not state["output_masks"].any()
    for key in ("history", "output_tokens", "output_scores"):
        torch.testing.assert_close(state[key], expected[key], rtol=0, atol=0)
