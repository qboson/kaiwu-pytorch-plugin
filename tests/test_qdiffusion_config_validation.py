"""Regression tests for QDiffusionConfig and QDiffusion generation-setting validation."""

from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from kaiwu.torch_plugin.quantum_ai._qdiffusion_config import (
    parse_decoding_strategy,
    validate_qdiffusion_config,
)
from kaiwu.torch_plugin.quantum_ai.qdiffusion import (
    EnergyModel,
    QDiffusion,
    QDiffusionConfig,
    SequenceTokenSpec,
)


class _TinyProposal(nn.Module):
    """Minimal proposal network over an 8-token vocabulary."""

    def __init__(self, vocab_size: int = 8) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 4)
        self.head = nn.Linear(4, vocab_size)
        self.call_count = 0

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Returns toy vocabulary logits and records each forward invocation."""
        self.call_count += 1
        return self.head(self.embedding(input_ids))


class _DeterministicRepeatProposal(nn.Module):
    """Proposal stub that deterministically emits repeated tokens on first pass."""

    def __init__(self, vocab_size: int = 10) -> None:
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))
        self.vocab_size = vocab_size
        self.call_count = 0

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Prefers token 5 on pass 1 to trigger repetition resampling, then token 6."""
        self.call_count += 1
        batch_size, seq_len = input_ids.shape
        logits = torch.full(
            (batch_size, seq_len, self.vocab_size),
            -20.0,
            dtype=torch.float32,
            device=input_ids.device,
        )
        preferred_token = 5 if self.call_count == 1 else 6
        logits[..., preferred_token] = 20.0
        logits[..., 7] = 10.0
        return logits + self.dummy * 0.0


class _TinyEnergy(EnergyModel):
    """Minimal conditioned energy scorer for generation tests."""

    def score_conditioned(
        self,
        noisy_tokens: torch.Tensor,
        candidate_tokens: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Returns summed masked candidate token ids as deterministic scalar energy."""
        del noisy_tokens
        return (candidate_tokens.to(torch.float32) * attention_mask.to(torch.float32)).sum(
            dim=1, keepdim=True
        )


class _FalsyConfig(SimpleNamespace):
    """Duck-typed config object whose truth value is always False."""

    def __bool__(self) -> bool:
        """Always evaluates to False to guard against truthiness fallbacks."""
        return False

    def with_updates(self, **overrides) -> "_FalsyConfig":
        """Returns a copy of this falsy config with updated fields."""
        return _FalsyConfig(**{**vars(self), **overrides})


def _token_spec() -> SequenceTokenSpec:
    return SequenceTokenSpec(pad_id=0, bos_id=1, eos_id=2, mask_id=3, x_id=4)


def _build_model(
    config: QDiffusionConfig | SimpleNamespace | None = None,
    proposal: nn.Module | None = None,
) -> QDiffusion:
    return QDiffusion(
        proposal_model=_TinyProposal() if proposal is None else proposal,
        energy_model=_TinyEnergy(),
        token_spec=_token_spec(),
        config=config,
        freeze_proposal=False,
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"resample_ratio": 0.0},
        {"resample_ratio": 0},
        {"resample_ratio": 1.0},
        {"resample_ratio": 1},
        {"resample_ratio": np.float16(0.5)},
        {"resample_ratio": np.float32(0.5)},
        {"resample_ratio": np.int64(1)},
        {"resample_ratio": Fraction(1, 3)},
        {"resample_top_p": 1e-6},
        {"resample_top_p": 0.5},
        {"resample_top_p": 1.0},
        {"resample_top_p": 1},
        {"resample_top_p": np.float16(0.5)},
        {"resample_top_p": np.float64(0.95)},
        {"resample_top_p": np.int64(1)},
        {"resample_top_p": Fraction(1, 2)},
        {"proposal_noise_scale": 0.0},
        {"proposal_noise_scale": 0},
        {"proposal_noise_scale": 2.5},
        {"proposal_noise_scale": np.float16(0.5)},
        {"proposal_noise_scale": np.float32(0.5)},
        {"proposal_noise_scale": np.int64(1)},
        {"proposal_noise_scale": np.uint64(2**63)},
        {"proposal_noise_scale": 2**100},
        {"proposal_noise_scale": Fraction(1, 2)},
        {"decoding_strategy": "reparam-uncond-deterministic-linear"},
        {"decoding_strategy": "reparam-cond-deterministic-cosine"},
        {"decoding_strategy": "reparam-uncond-stochastic0.5-cosine"},
        {"decoding_strategy": "reparam-cond-stochastic0-linear"},
        {"decoding_strategy": "reparam-uncond-stochastic0.0-cosine"},
        {"decoding_strategy": "reparam-uncond-stochastic1.5-linear"},
        {"decoding_strategy": "reparam-uncond-stochastic1e2-cosine"},
        {"decoding_strategy": "reparam-uncond-stochastic1e+2-linear"},
        {"decoding_strategy": "custom-cond-stochastic0.25-cosine"},
    ],
)
def test_valid_generation_settings_construct_cleanly(kwargs):
    """Valid boundary thresholds, real scalar types, and decoding strategies pass."""
    config = QDiffusionConfig(**kwargs)
    model = _build_model(config)
    validated = validate_qdiffusion_config(config)
    assert model.config is config
    assert isinstance(validated.resample_ratio, float)
    assert isinstance(validated.resample_top_p, float)
    assert isinstance(validated.proposal_noise_scale, float)


@pytest.mark.parametrize(
    "config_kwargs",
    [
        {},
        {
            "decoding_strategy": "reparam-uncond-stochastic0.5-cosine",
            "resample_ratio": 0.0,
            "resample_top_p": 1.0,
            "proposal_noise_scale": 0.0,
        },
        {
            "decoding_strategy": "reparam-cond-stochastic0.25-linear",
            "resample_ratio": 1.0,
            "resample_top_p": 0.9,
            "proposal_noise_scale": 0.5,
        },
        {
            "decoding_strategy": "reparam-uncond-stochastic0.25-cosine",
            "resample_ratio": Fraction(1, 3),
            "resample_top_p": Fraction(1, 2),
            "proposal_noise_scale": Fraction(1, 2),
        },
        {
            "decoding_strategy": "reparam-cond-deterministic-cosine",
            "resample_ratio": np.float16(0.25),
            "resample_top_p": np.float16(0.5),
            "proposal_noise_scale": np.int64(1),
        },
        {
            "decoding_strategy": "reparam-uncond-deterministic-linear",
            "proposal_noise_scale": np.uint64(2**63),
        },
        {
            "decoding_strategy": "reparam-uncond-deterministic-linear",
            "proposal_noise_scale": 2**100,
        },
    ],
)
def test_valid_configs_execute_generate_and_objective_end_to_end(config_kwargs):
    """Default, stochastic/cosine, Fraction, and NumPy configs run end-to-end cleanly."""
    torch.manual_seed(0)
    model = _build_model(QDiffusionConfig(num_candidates=2, **config_kwargs))
    inputs = torch.tensor([[1, 5, 6, 7, 2, 0]], dtype=torch.long)

    state = model.generate(inputs, max_steps=2, return_state=True)
    outputs = model.objective({"targets": inputs})

    assert state["output_tokens"].shape == inputs.shape
    assert state["output_scores"].shape == inputs.shape
    assert torch.isfinite(state["output_scores"]).all()
    assert torch.isfinite(outputs["energy_objective"]).all()


@pytest.mark.parametrize(
    ("ratio", "top_p", "noise_scale"),
    [
        (0.0, 1.0, 0.0),
        (0.0, 1e-6, 0.0),
        (Fraction(1, 3), Fraction(1, 2), Fraction(1, 2)),
        (np.float16(0.25), np.float16(0.5), np.int64(1)),
    ],
)
def test_deterministic_resample_path_executes_with_boundary_and_real_types(
    ratio, top_p, noise_scale
):
    """Boundary thresholds and Fraction/NumPy reals execute _resample without TypeError."""
    torch.manual_seed(0)
    proposal = _DeterministicRepeatProposal()
    config = QDiffusionConfig(
        num_candidates=1,
        proposal_temperature=0.0,
        proposal_noise_scale=noise_scale,
        disable_resample=False,
        resample_ratio=ratio,
        resample_top_p=top_p,
    )
    model = _build_model(config, proposal=proposal)
    inputs = torch.tensor([[1, 5, 5, 5, 2, 0]], dtype=torch.long)

    state = model.generate(inputs, max_steps=1, return_state=True)

    assert proposal.call_count == 2
    assert state["output_tokens"].shape == inputs.shape
    assert torch.isfinite(state["output_scores"]).all()


@pytest.mark.parametrize(
    "bad_ratio",
    [
        -0.1,
        -1e-9,
        Fraction(-1, 10**400),
        1.0 + 1e-9,
        Fraction(10**400 + 1, 10**400),
        Fraction(10**400, 1),
        1.1,
        10**400,
        float("nan"),
        float("inf"),
        float("-inf"),
        np.float32("nan"),
        True,
        False,
        np.bool_(True),
        "0.25",
        None,
    ],
)
@pytest.mark.parametrize("disable_resample", [False, True])
def test_invalid_resample_ratio_rejected(bad_ratio, disable_resample):
    """Out-of-range, non-finite, boolean, or non-numeric resample_ratio fails fast."""
    with pytest.raises(ValueError, match="resample_ratio"):
        QDiffusionConfig(resample_ratio=bad_ratio, disable_resample=disable_resample)


@pytest.mark.parametrize(
    "bad_top_p",
    [
        0,
        0.0,
        -0.0,
        -0.1,
        Fraction(-1, 10**400),
        Fraction(1, 10**400),
        1.0 + 1e-9,
        Fraction(10**400 + 1, 10**400),
        1.1,
        10**400,
        float("nan"),
        float("inf"),
        float("-inf"),
        np.float32("inf"),
        True,
        False,
        np.bool_(False),
        "0.95",
        None,
    ],
)
def test_invalid_resample_top_p_rejected(bad_top_p):
    """resample_top_p outside (0, 1] or non-finite/non-numeric fails fast."""
    with pytest.raises(ValueError, match="resample_top_p"):
        QDiffusionConfig(resample_top_p=bad_top_p)


@pytest.mark.parametrize(
    "bad_scale",
    [
        -1e-9,
        -0.1,
        -1.0,
        Fraction(-1, 10**400),
        Fraction(10**400, 1),
        10**400,
        float("nan"),
        float("inf"),
        float("-inf"),
        np.float32("-inf"),
        True,
        False,
        np.bool_(True),
        "1.0",
        None,
    ],
)
def test_invalid_proposal_noise_scale_rejected(bad_scale):
    """Negative, non-finite, boolean, or non-numeric proposal_noise_scale fails fast."""
    with pytest.raises(ValueError, match="proposal_noise_scale"):
        QDiffusionConfig(proposal_noise_scale=bad_scale)


@pytest.mark.parametrize(
    "bad_strategy",
    [
        None,
        123,
        ["reparam", "uncond", "deterministic", "linear"],
        "",
        "reparam",
        "reparam-uncond-deterministic",
        "reparam-uncond-deterministic-linear-extra",
        "-uncond-deterministic-linear",
        " -uncond-deterministic-linear",
        "reparam -uncond-deterministic-linear",
        "\x00-uncond-deterministic-linear",
        "reparam-unknown-deterministic-linear",
        "reparam-COND-deterministic-linear",
        "reparam--deterministic-linear",
        "reparam-uncond-random-linear",
        "reparam-uncond-stochastic-linear",
        "reparam-uncond-stochasticabc-linear",
        "reparam-uncond-stochasticnan-linear",
        "reparam-uncond-stochasticNaN-linear",
        "reparam-uncond-stochasticinf-linear",
        "reparam-uncond-stochasticInfinity-linear",
        "reparam-uncond-stochastic1e400-linear",
        "reparam-uncond-stochastic1e-2-linear",
        "reparam-uncond-stochastic+0.5-linear",
        "reparam-uncond-stochastic 0.5-linear",
        "reparam-uncond-stochastic_1-linear",
        "reparam-uncond-stochastic1_0-linear",
        "reparam-uncond-stochastic\uff12-linear",
        "reparam-uncond-stochastic-0.5-linear",
        "reparam-uncond-deterministic-exponential",
        "reparam-uncond-deterministic-LINEAR",
        "reparam-uncond-deterministic-",
    ],
)
def test_invalid_decoding_strategy_rejected(bad_strategy):
    """Malformed or unsupported decoding_strategy fails at construction."""
    with pytest.raises(ValueError, match="decoding_strategy"):
        QDiffusionConfig(decoding_strategy=bad_strategy)


@pytest.mark.parametrize(
    ("field_name", "bad_value"),
    [
        ("resample_ratio", -0.1),
        ("resample_ratio", 1.1),
        ("resample_top_p", 0.0),
        ("proposal_noise_scale", -0.5),
        ("decoding_strategy", "reparam-bad-deterministic-linear"),
    ],
)
def test_qdiffusion_rejects_mutated_config_at_construction(field_name, bad_value):
    """Mutating a valid QDiffusionConfig before passing it to QDiffusion still fails."""
    config = QDiffusionConfig()
    setattr(config, field_name, bad_value)
    with pytest.raises(ValueError, match=field_name):
        _build_model(config)


def test_qdiffusion_preserves_and_validates_falsy_custom_config():
    """Falsy custom config objects are neither replaced by defaults nor skipped."""
    valid_falsy = _FalsyConfig(
        num_diffusion_timesteps=8,
        use_coupled_sampling=False,
        num_candidates=1,
        proposal_temperature=0.0,
        proposal_noise_scale=0.5,
        energy_temperature=1.0,
        disable_resample=False,
        resample_ratio=0.4,
        resample_top_p=0.9,
        decoding_strategy="reparam-uncond-deterministic-linear",
    )
    model = _build_model(valid_falsy)
    assert model.config is valid_falsy

    invalid_falsy = valid_falsy.with_updates(resample_ratio=1.5)
    with pytest.raises(ValueError, match="resample_ratio"):
        _build_model(invalid_falsy)


@pytest.mark.parametrize(
    ("field_name", "bad_value"),
    [
        ("resample_ratio", -0.1),
        ("resample_top_p", 0.0),
        ("proposal_noise_scale", -1.0),
        ("decoding_strategy", "reparam-uncond-stochasticnan-linear"),
    ],
)
def test_post_construction_mutation_fails_before_proposal_forward(
    field_name, bad_value
):
    """Mutated invalid config fails in step() and objective() with zero forward calls."""
    proposal = _TinyProposal()
    model = _build_model(
        QDiffusionConfig(num_candidates=1, disable_resample=True),
        proposal=proposal,
    )
    inputs = torch.tensor([[1, 5, 6, 2, 0]], dtype=torch.long)
    state = model.initialize_state(inputs, max_steps=1)

    setattr(model.config, field_name, bad_value)
    with pytest.raises(ValueError, match=field_name):
        model.step(state)
    with pytest.raises(ValueError, match=field_name):
        model.objective({"targets": inputs})
    assert proposal.call_count == 0


@pytest.mark.parametrize(
    ("field_name", "bad_value"),
    [
        ("resample_ratio", -0.5),
        ("resample_top_p", 0.0),
    ],
)
def test_direct_resample_rejects_mutated_config_without_mutating_tokens(
    field_name, bad_value
):
    """Direct _resample() calls validate config before mutating tokens or calling forward."""
    proposal = _DeterministicRepeatProposal()
    model = _build_model(QDiffusionConfig(num_candidates=1), proposal=proposal)
    tokens = torch.tensor([[1, 5, 5, 5, 2, 0]], dtype=torch.long)
    scores = torch.zeros_like(tokens, dtype=torch.float32)
    editable = torch.tensor([[False, True, True, True, False, False]])
    original_tokens = tokens.clone()
    original_scores = scores.clone()

    setattr(model.config, field_name, bad_value)
    with pytest.raises(ValueError, match=field_name):
        # pylint: disable=protected-access
        model._resample(tokens, scores, editable)

    assert proposal.call_count == 0
    assert torch.equal(tokens, original_tokens)
    assert torch.equal(scores, original_scores)


def test_direct_reparam_decoding_rejects_invalid_strategy():
    """Direct _reparam_decoding() calls reject invalid decoding_strategy with ValueError."""
    model = _build_model(QDiffusionConfig(num_candidates=1, disable_resample=True))
    tokens = torch.tensor([[1, 5, 6, 2, 0]], dtype=torch.long)
    scores = torch.zeros_like(tokens, dtype=torch.float32)
    mask = torch.tensor([[False, True, True, False, False]])

    with pytest.raises(ValueError, match="decoding_strategy"):
        # pylint: disable=protected-access
        model._reparam_decoding(
            output_tokens=tokens.clone(),
            output_scores=scores.clone(),
            step_tokens=tokens.clone(),
            step_scores=scores.clone(),
            decoding_strategy="reparam-uncond-stochasticnan-linear",
            still_noisy_mask=mask,
            editable_token_mask=mask,
            t=1,
            max_step=1,
            noise=3,
        )


def test_parse_decoding_strategy_returns_expected_components():
    """Parsed components match deterministic and stochastic decoding contracts."""
    assert parse_decoding_strategy("reparam-uncond-deterministic-linear") == (
        "uncond",
        None,
        "linear",
    )
    assert parse_decoding_strategy("reparam-cond-stochastic0.5-cosine") == (
        "cond",
        0.5,
        "cosine",
    )
    assert parse_decoding_strategy("custom-uncond-stochastic0-linear") == (
        "uncond",
        0.0,
        "linear",
    )
    assert parse_decoding_strategy("reparam-uncond-stochastic1e+2-linear") == (
        "uncond",
        100.0,
        "linear",
    )
