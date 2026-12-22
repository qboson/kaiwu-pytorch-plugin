# -*- coding: utf-8 -*-
# Copyright (C) 2022-2026 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for validating token batches in QDiffusion.energy."""

from __future__ import annotations

import importlib
import warnings

import pytest
import torch
from torch import nn

from kaiwu.torch_plugin.quantum_ai._qdiffusion_energy_inputs import (
    validate_energy_inputs,
)
from kaiwu.torch_plugin.quantum_ai.qdiffusion import (
    EnergyModel,
    QDiffusion,
    QDiffusionConfig,
    SequenceTokenSpec,
)


class _DummyProposal(nn.Module):
    """Minimal proposal network for offline QDiffusion construction."""

    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, vocab_size)

    def forward(self, input_ids: torch.Tensor, **kwargs) -> torch.Tensor:
        """Return token logits with the expected vocabulary width."""
        del kwargs
        return self.embedding(input_ids)


class _RecordingEnergyModel(EnergyModel):
    """EnergyModel subclass recording calls and returning deterministic energies."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    def score_conditioned(
        self,
        noisy_tokens: torch.Tensor,
        candidate_tokens: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Record call arguments and return a [batch, 1] score tensor."""
        self.calls.append((noisy_tokens, candidate_tokens, attention_mask))
        masked_candidates = candidate_tokens.to(torch.float32) * attention_mask.to(
            torch.float32
        )
        return (
            masked_candidates.sum(dim=1, keepdim=True)
            - noisy_tokens.to(torch.float32).sum(dim=1, keepdim=True)
        )


def _build_model() -> tuple[QDiffusion, _RecordingEnergyModel]:
    """Construct a lightweight offline QDiffusion instance for energy tests."""
    energy = _RecordingEnergyModel()
    model = QDiffusion(
        proposal_model=_DummyProposal(vocab_size=8),
        energy_model=energy,
        token_spec=SequenceTokenSpec(pad_id=0, bos_id=1, eos_id=2, mask_id=3, x_id=4),
        config=QDiffusionConfig(num_diffusion_timesteps=4, num_candidates=1),
    )
    return model, energy


@pytest.mark.parametrize(
    ("noisy_shape", "cand_shape"),
    [
        ((1, 5), (3, 5)),
        ((2, 5), (3, 5)),
        ((0, 5), (2, 5)),
        ((2, 5), (0, 5)),
    ],
)
def test_energy_rejects_mismatched_batch_sizes_without_calling_scorer(
    noisy_shape: tuple[int, int],
    cand_shape: tuple[int, int],
) -> None:
    """Mismatched batch sizes raise ValueError before invoking energy_model."""
    model, energy = _build_model()
    noisy = torch.ones(noisy_shape, dtype=torch.long)
    cand = torch.ones(cand_shape, dtype=torch.long)

    with pytest.raises(
        ValueError,
        match=(
            "noisy_tokens and candidate_tokens must have the same batch size, "
            f"got {noisy_shape[0]} and {cand_shape[0]}."
        ),
    ):
        model.energy(noisy, cand)

    assert not energy.calls


@pytest.mark.parametrize("bad_shape", [(), (5,), (2, 3, 4)])
def test_energy_rejects_non_2d_token_batches(bad_shape: tuple[int, ...]) -> None:
    """Non-2D noisy_tokens or candidate_tokens raise ValueError with argument name."""
    model, energy = _build_model()
    valid = torch.ones((2, 5), dtype=torch.long)
    bad = torch.ones(bad_shape, dtype=torch.long)

    with pytest.raises(
        ValueError,
        match=r"noisy_tokens must be a 2D tensor of shape \(batch_size, seq_len\)",
    ):
        model.energy(bad, valid)

    with pytest.raises(
        ValueError,
        match=r"candidate_tokens must be a 2D tensor of shape \(batch_size, seq_len\)",
    ):
        model.energy(valid, bad)

    assert not energy.calls


def test_energy_rejects_non_dense_special_and_non_integer_tokens() -> None:
    """Non-tensor, nested, sparse, quantized, bool, float, and complex tokens raise TypeError."""
    model, energy = _build_model()
    valid = torch.ones((2, 4), dtype=torch.long)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        ragged_nested = torch.nested.nested_tensor([[1, 5], [1, 5, 2]], dtype=torch.long)
        jagged_nested = torch.nested.nested_tensor(
            [[1, 5], [1, 5, 2]], dtype=torch.long, layout=torch.jagged
        )
        quant_2d = torch.quantize_per_tensor(torch.ones((2, 4)), 1.0, 0, torch.qint8)
        sparse_csr = valid.to_sparse_csr()
    sparse_coo = valid.to_sparse_coo()

    for bad_tensor in (
        None,
        [[1, 5, 2, 0]],
        ragged_nested,
        jagged_nested,
        sparse_coo,
        sparse_csr,
        quant_2d,
    ):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises(
                TypeError,
                match=r"noisy_tokens must be a dense strided non-quantized torch\.Tensor\.",
            ):
                model.energy(bad_tensor, valid)
            with pytest.raises(
                TypeError,
                match=r"candidate_tokens must be a dense strided non-quantized torch\.Tensor\.",
            ):
                model.energy(valid, bad_tensor)
        assert not caught

    for bad_dtype in (torch.bool, torch.float32, torch.float64, torch.complex64):
        bad_dt = torch.ones((2, 4), dtype=bad_dtype)
        with pytest.raises(
            TypeError, match="noisy_tokens must be an integer token tensor"
        ):
            model.energy(bad_dt, valid)
        with pytest.raises(
            TypeError, match="candidate_tokens must be an integer token tensor"
        ):
            model.energy(valid, bad_dt)

    assert not energy.calls


def test_energy_validates_explicit_attention_mask() -> None:
    """Explicit attention_mask must be dense, non-complex, and match candidate_tokens.shape."""
    model, energy = _build_model()
    noisy = torch.tensor([[1, 5, 6, 2], [1, 6, 5, 2]], dtype=torch.long)
    cand = torch.tensor([[1, 5, 6, 0], [1, 6, 5, 0]], dtype=torch.long)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        ragged_nested = torch.nested.nested_tensor([[True, False], [True]])
        quant_mask = torch.quantize_per_tensor(torch.ones((2, 4)), 1.0, 0, torch.quint8)
    sparse_mask = torch.ones((2, 4), dtype=torch.bool).to_sparse_coo()

    for bad_mask in ([[True] * 4], ragged_nested, sparse_mask, quant_mask):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises(
                TypeError,
                match=r"attention_mask must be a dense strided non-quantized torch\.Tensor\.",
            ):
                model.energy(noisy, cand, attention_mask=bad_mask)
        assert not caught

    with pytest.raises(
        TypeError, match="attention_mask must not have a complex dtype"
    ):
        model.energy(noisy, cand, attention_mask=torch.ones((2, 4), dtype=torch.complex64))

    for wrong_shape in ((4,), (3, 4), (2, 3), (2, 4, 1)):
        with pytest.raises(
            ValueError,
            match=r"attention_mask must have shape \(2, 4\) matching candidate_tokens",
        ):
            model.energy(noisy, cand, attention_mask=torch.ones(wrong_shape, dtype=torch.bool))

    assert not energy.calls

    for valid_mask in (
        torch.tensor([[True, True, True, False], [True, True, False, False]]),
        torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]], dtype=torch.long),
        torch.tensor([[1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 0.0, 0.0]], dtype=torch.float32),
    ):
        scores = model.energy(noisy, cand, attention_mask=valid_mask)
        assert scores.shape == (2, 1)
        assert torch.isfinite(scores).all()


@pytest.mark.parametrize("dtype", [torch.int64, torch.int32, torch.uint8])
def test_energy_accepts_valid_batches_including_distinct_seq_len_and_empty_matching(
    dtype: torch.dtype,
) -> None:
    """Valid 2D integer batches with matching batch size pass unchanged."""
    model, energy = _build_model()
    noisy = torch.tensor([[1, 5, 2], [1, 6, 2]], dtype=dtype)
    cand = torch.tensor([[1, 5, 6, 2, 0], [1, 6, 5, 2, 0]], dtype=dtype)

    scores = model.energy(noisy, cand)
    assert scores.shape == (2, 1)
    assert torch.isfinite(scores).all()
    assert len(energy.calls) == 1
    assert energy.calls[0][0] is noisy
    assert energy.calls[0][1] is cand
    assert torch.equal(energy.calls[0][2], cand.ne(0))

    empty_noisy = torch.zeros((0, 3), dtype=dtype)
    empty_cand = torch.zeros((0, 5), dtype=dtype)
    empty_scores = model.energy(empty_noisy, empty_cand)
    assert empty_scores.shape == (0, 1)


def test_validate_energy_inputs_returns_inputs_and_preserves_public_module() -> None:
    """Direct validator returns inputs unchanged and preserves QDiffusion.__module__."""
    noisy = torch.tensor([[1, 5, 2]], dtype=torch.long)
    cand = torch.tensor([[1, 6, 2]], dtype=torch.long)
    mask = torch.tensor([[True, True, True]])

    out_n, out_c, out_m = validate_energy_inputs(noisy, cand, mask)
    assert out_n is noisy
    assert out_c is cand
    assert out_m is mask

    out_n2, out_c2, out_m2 = validate_energy_inputs(noisy, cand, None)
    assert out_n2 is noisy
    assert out_c2 is cand
    assert out_m2 is None

    qdiff_mod = importlib.import_module("kaiwu.torch_plugin.qdiffusion")
    assert qdiff_mod.QDiffusion.__module__ == "kaiwu.torch_plugin.qdiffusion"
