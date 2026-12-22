# -*- coding: utf-8 -*-
# Copyright (C) 2022-2026 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for SequenceTokenSpec special-token id validation."""

from dataclasses import FrozenInstanceError, replace
from decimal import Decimal
from enum import IntEnum
from fractions import Fraction
import importlib
import io
from itertools import combinations
import pickle

import numpy as np
import pytest
import torch

from kaiwu.torch_plugin.quantum_ai.qdiffusion import (
    EnergyModel,
    QDiffusion,
    QDiffusionConfig,
    SequenceTokenSpec,
)

_MAX_INT64 = (1 << 63) - 1
_ALL_ID_FIELDS = ("mask_id", "pad_id", "bos_id", "eos_id", "x_id")
_REQUIRED_ID_FIELDS = ("mask_id", "pad_id", "bos_id", "eos_id")


class _IntSubclass(int):
    """Custom int subclass to verify normalization to plain Python int."""


class _TokenEnum(IntEnum):
    """IntEnum subclass to verify enum normalization to plain Python int."""

    MASK = 3
    PAD = 0
    BOS = 1
    EOS = 2
    RESERVED = 4


class _DummyProposal(torch.nn.Module):
    """Minimal proposal model for QDiffusion end-to-end token spec checks."""

    def __init__(self, vocab_size: int = 10) -> None:
        super().__init__()
        self.embed = torch.nn.Embedding(vocab_size, 4)
        self.proj = torch.nn.Linear(4, vocab_size)

    def forward(self, input_tokens: torch.Tensor) -> torch.Tensor:
        """Project token embeddings to vocabulary logits."""
        return self.proj(self.embed(input_tokens))


class _DummyEnergyModel(EnergyModel):
    """Minimal energy model for offline QDiffusion forward/generate tests."""

    def score_conditioned(
        self,
        noisy_tokens: torch.Tensor,
        candidate_tokens: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        del noisy_tokens, attention_mask
        return candidate_tokens.float().mean(dim=-1)


def _base_kwargs(*, include_x: bool = True) -> dict:
    kwargs = {"mask_id": 3, "pad_id": 0, "bos_id": 1, "eos_id": 2}
    if include_x:
        kwargs["x_id"] = 4
    return kwargs


@pytest.mark.parametrize("field_a,field_b", list(combinations(_ALL_ID_FIELDS, 2)))
def test_duplicate_special_token_ids_raise_value_error(field_a, field_b):
    """Every pair among mask/pad/bos/eos/x must be strictly distinct."""
    kwargs = _base_kwargs(include_x=True)
    kwargs[field_b] = kwargs[field_a]

    with pytest.raises(
        ValueError,
        match=f"Duplicate special token id {kwargs[field_a]}.*{field_a}.*{field_b}",
    ):
        SequenceTokenSpec(**kwargs)


@pytest.mark.parametrize("field_name", _REQUIRED_ID_FIELDS)
@pytest.mark.parametrize(
    "bad_value",
    [
        None,
        True,
        False,
        0.0,
        1.5,
        float("nan"),
        float("inf"),
        float("-inf"),
        "0",
        torch.tensor(5),
        np.array(5, dtype=np.int64),
        np.float32(5.0),
        np.bool_(True),
        Decimal("5"),
        Fraction(5, 1),
        complex(5, 0),
        [5],
    ],
)
def test_required_fields_reject_non_integral_and_bool_values(field_name, bad_value):
    """Required special-token ids reject bool, float, None, Tensor, 0-D ndarray, and strings."""
    kwargs = _base_kwargs(include_x=False)
    kwargs[field_name] = bad_value

    with pytest.raises(ValueError, match=f"{field_name}.*non-negative integer"):
        SequenceTokenSpec(**kwargs)


@pytest.mark.parametrize(
    "bad_value",
    [
        True,
        False,
        4.0,
        4.5,
        float("nan"),
        float("inf"),
        "4",
        torch.tensor(4),
        np.array(4, dtype=np.int64),
        np.float64(4.0),
        np.bool_(False),
        Decimal("4"),
        Fraction(4, 1),
    ],
)
def test_optional_x_id_rejects_non_integral_and_bool_values(bad_value):
    """Optional x_id accepts None, but rejects bool, float, Tensor, 0-D ndarray, and non-ints."""
    kwargs = _base_kwargs(include_x=False)
    kwargs["x_id"] = bad_value

    with pytest.raises(ValueError, match="x_id.*non-negative integer"):
        SequenceTokenSpec(**kwargs)


@pytest.mark.parametrize("field_name", _ALL_ID_FIELDS)
@pytest.mark.parametrize("bad_value", [-1, -100, np.int64(-1), -(1 << 100)])
def test_negative_token_ids_raise_value_error(field_name, bad_value):
    """Negative integers on any token-id field must raise ValueError."""
    kwargs = _base_kwargs(include_x=True)
    kwargs[field_name] = bad_value

    with pytest.raises(ValueError, match=f"{field_name}.*non-negative integer"):
        SequenceTokenSpec(**kwargs)


@pytest.mark.parametrize("field_name", _ALL_ID_FIELDS)
@pytest.mark.parametrize(
    "overflow_value",
    [_MAX_INT64 + 1, 1 << 64, 1 << 100, np.uint64(_MAX_INT64 + 1)],
)
def test_token_ids_exceeding_int64_range_raise_value_error(field_name, overflow_value):
    """Token ids exceeding signed 64-bit integer range must fail fast at construction."""
    kwargs = _base_kwargs(include_x=True)
    kwargs[field_name] = overflow_value

    with pytest.raises(ValueError, match=f"{field_name}.*signed 64-bit"):
        SequenceTokenSpec(**kwargs)


def test_valid_spec_without_x_id_and_with_boundary_ids():
    """Valid specs accept x_id=None, id=0, max int64 id, and preserve tokenizer."""
    sentinel_tokenizer = object()
    spec = SequenceTokenSpec(
        mask_id=0,
        pad_id=1,
        bos_id=2,
        eos_id=_MAX_INT64,
        x_id=None,
        tokenizer=sentinel_tokenizer,
    )

    assert spec.mask_id == 0
    assert spec.pad_id == 1
    assert spec.bos_id == 2
    assert spec.eos_id == _MAX_INT64
    assert spec.x_id is None
    assert spec.tokenizer is sentinel_tokenizer
    assert isinstance(hash(spec), int)


def test_unhashable_tokenizer_construction_and_replace():
    """Unhashable tokenizer objects construct and replace without triggering hash()."""
    tok = {"vocab_size": 10}
    spec = SequenceTokenSpec(
        mask_id=3, pad_id=0, bos_id=1, eos_id=2, x_id=4, tokenizer=tok
    )
    assert spec.tokenizer is tok

    updated = replace(spec, x_id=5)
    assert updated.x_id == 5
    assert updated.tokenizer is tok


def test_integral_subtypes_and_int_enum_normalize_to_plain_python_int():
    """NumPy integer scalars, IntEnum, and int subclasses normalize to plain Python int."""
    spec = SequenceTokenSpec(
        mask_id=np.uint64(3),
        pad_id=np.int32(0),
        bos_id=np.int64(1),
        eos_id=np.uint8(2),
        x_id=_IntSubclass(4),
    )
    enum_spec = SequenceTokenSpec(
        mask_id=_TokenEnum.MASK,
        pad_id=_TokenEnum.PAD,
        bos_id=_TokenEnum.BOS,
        eos_id=_TokenEnum.EOS,
        x_id=_TokenEnum.RESERVED,
    )

    for candidate in (spec, enum_spec):
        for field_name, expected in (
            ("mask_id", 3),
            ("pad_id", 0),
            ("bos_id", 1),
            ("eos_id", 2),
            ("x_id", 4),
        ):
            actual = getattr(candidate, field_name)
            assert actual.__class__ is int
            assert actual == expected
        assert candidate == SequenceTokenSpec(
            mask_id=3, pad_id=0, bos_id=1, eos_id=2, x_id=4
        )

    with pytest.raises(ValueError, match="Duplicate special token id 3.*mask_id.*x_id"):
        SequenceTokenSpec(
            mask_id=np.uint64(3),
            pad_id=0,
            bos_id=1,
            eos_id=2,
            x_id=_IntSubclass(3),
        )


def test_public_module_identity_and_pickle_torch_save_compatibility():
    """SequenceTokenSpec preserves public __module__ and checkpoint serialization paths."""
    public_mod = importlib.import_module("kaiwu.torch_plugin.qdiffusion")
    impl_mod = importlib.import_module("kaiwu.torch_plugin.quantum_ai.qdiffusion")
    spec_cls = public_mod.SequenceTokenSpec

    assert spec_cls is impl_mod.SequenceTokenSpec
    assert spec_cls.__module__ == "kaiwu.torch_plugin.qdiffusion"

    spec = spec_cls(mask_id=3, pad_id=0, bos_id=1, eos_id=2, x_id=4)
    pickled = pickle.dumps(spec)
    assert b"kaiwu.torch_plugin.qdiffusion" in pickled
    assert b"_qdiffusion_token_spec" not in pickled
    assert pickle.loads(pickled) == spec

    buf = io.BytesIO()
    torch.save(spec, buf)
    saved = buf.getvalue()
    assert b"kaiwu.torch_plugin.qdiffusion" in saved
    assert b"_qdiffusion_token_spec" not in saved
    buf.seek(0)
    assert torch.load(buf, weights_only=False) == spec


def test_frozen_immutability_and_dataclasses_replace_validation():
    """SequenceTokenSpec remains frozen and re-validates on dataclasses.replace()."""
    spec = SequenceTokenSpec(**_base_kwargs(include_x=True))

    with pytest.raises(FrozenInstanceError):
        spec.mask_id = 9  # type: ignore[misc]

    with pytest.raises(ValueError, match="Duplicate special token id 3"):
        replace(spec, pad_id=3)
    with pytest.raises(ValueError, match="x_id.*non-negative integer"):
        replace(spec, x_id=-1)

    updated = replace(spec, x_id=None)
    assert updated.x_id is None
    assert updated.mask_id == 3


@pytest.mark.parametrize("x_id", [_IntSubclass(4), None])
def test_normalized_token_spec_runs_qdiffusion_end_to_end(x_id):
    """Normalized SequenceTokenSpec runs QDiffusion objective/generate with or without x_id."""
    torch.manual_seed(0)
    spec = SequenceTokenSpec(
        mask_id=np.uint64(3),
        pad_id=np.int64(0),
        bos_id=np.int32(1),
        eos_id=np.uint8(2),
        x_id=x_id,
    )
    model = QDiffusion(
        proposal_model=_DummyProposal(vocab_size=10),
        energy_model=_DummyEnergyModel(),
        token_spec=spec,
        config=QDiffusionConfig(
            num_diffusion_timesteps=4,
            num_candidates=2,
            disable_resample=True,
        ),
        device="cpu",
    )

    targets = torch.tensor([[1, 5, 6, 7, 2, 0]], dtype=torch.long)
    obj = model.objective({"targets": targets})
    assert torch.isfinite(obj["energy_objective"]).all()
    assert obj["loss_mask"].shape == targets.shape
    assert not bool(obj["loss_mask"][0, -1])

    masked_input = torch.tensor([[1, 3, 3, 3, 2, 0]], dtype=torch.long)
    generated = model.generate(masked_input, max_steps=2)
    assert generated.shape == masked_input.shape
    assert int(generated[0, 0]) == 1
    assert int(generated[0, 4]) == 2
    assert int(generated[0, 5]) == 0
    forbidden = {0, 1, 2, 3} if x_id is None else {0, 1, 2, 3, 4}
    assert set(generated[0, 1:4].tolist()).isdisjoint(forbidden)
