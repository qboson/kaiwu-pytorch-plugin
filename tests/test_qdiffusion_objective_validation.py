# -*- coding: utf-8 -*-
# Copyright (C) 2022-2026 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for validating target batches in QDiffusion.objective."""

from __future__ import annotations

import importlib
import warnings

import pytest
import torch
from torch import nn

from kaiwu.torch_plugin.quantum_ai._qdiffusion_objective import (
    validate_objective_targets,
)
from kaiwu.torch_plugin.quantum_ai.qdiffusion import (
    EnergyModel,
    QDiffusion,
    QDiffusionConfig,
    SequenceTokenSpec,
)


class _CountingProposal(nn.Module):
    """Minimal proposal network counting forward invocations."""

    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, vocab_size)
        self.calls = 0

    def forward(self, input_ids: torch.Tensor, **kwargs) -> torch.Tensor:
        """Record each forward call and return token logits."""
        del kwargs
        self.calls += 1
        return self.embedding(input_ids)


class _CountingEnergyModel(EnergyModel):
    """Minimal EnergyModel subclass tracking score_conditioned calls and stats."""

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def score_conditioned(
        self,
        noisy_tokens: torch.Tensor,
        candidate_tokens: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Record call count, update diagnostics, and return deterministic energies."""
        del attention_mask
        self.calls += 1
        self._last_stats = {"calls": torch.tensor(float(self.calls))}
        return (
            candidate_tokens.to(torch.float32).sum(dim=1, keepdim=True)
            - noisy_tokens.to(torch.float32).sum(dim=1, keepdim=True)
        )


def _build_model(
    *, use_coupled_sampling: bool = False
) -> tuple[QDiffusion, _CountingProposal, _CountingEnergyModel]:
    """Construct a lightweight offline QDiffusion instance for objective tests."""
    proposal = _CountingProposal(vocab_size=8)
    energy = _CountingEnergyModel()
    model = QDiffusion(
        proposal_model=proposal,
        energy_model=energy,
        token_spec=SequenceTokenSpec(pad_id=0, bos_id=1, eos_id=2, mask_id=3, x_id=4),
        config=QDiffusionConfig(
            num_diffusion_timesteps=8,
            use_coupled_sampling=use_coupled_sampling,
            num_candidates=2,
            proposal_temperature=0.0,
            disable_resample=True,
        ),
        freeze_proposal=False,
    )
    return model, proposal, energy


@pytest.mark.parametrize("use_coupled_sampling", [False, True])
@pytest.mark.parametrize("shape", [(0, 5), (0, 1), (0, 0)])
def test_objective_rejects_empty_target_batch_without_side_effects(
    use_coupled_sampling: bool,
    shape: tuple[int, int],
) -> None:
    """Empty target batches raise ValueError before touching RNG or submodules."""
    model, proposal, energy = _build_model(use_coupled_sampling=use_coupled_sampling)
    rng_before = torch.random.get_rng_state()

    with pytest.raises(
        ValueError,
        match=r"batch\['targets'\] must have a non-empty batch dimension \(got batch_size=0\)\.",
    ):
        model.objective({"targets": torch.zeros(shape, dtype=torch.long)})

    assert proposal.calls == 0
    assert energy.calls == 0
    assert not energy.get_last_stats()
    assert torch.equal(torch.random.get_rng_state(), rng_before)


@pytest.mark.parametrize("use_coupled_sampling", [False, True])
def test_objective_rejects_zero_sequence_length_without_side_effects(
    use_coupled_sampling: bool,
) -> None:
    """Zero-length sequences raise ValueError before touching RNG or submodules."""
    model, proposal, energy = _build_model(use_coupled_sampling=use_coupled_sampling)
    rng_before = torch.random.get_rng_state()

    with pytest.raises(
        ValueError,
        match=r"batch\['targets'\] must have a positive sequence length \(got seq_len=0\)\.",
    ):
        model.objective({"targets": torch.zeros((2, 0), dtype=torch.long)})

    assert proposal.calls == 0
    assert energy.calls == 0
    assert torch.equal(torch.random.get_rng_state(), rng_before)


@pytest.mark.parametrize(
    "bad_shape",
    [(), (5,), (2, 3, 4)],
)
def test_objective_rejects_non_2d_targets(bad_shape: tuple[int, ...]) -> None:
    """Non-2D target tensors raise ValueError with shape context."""
    model, proposal, energy = _build_model()

    with pytest.raises(
        ValueError,
        match=r"batch\['targets'\] must be a 2D tensor of shape \(batch_size, seq_len\)",
    ):
        model.objective({"targets": torch.ones(bad_shape, dtype=torch.long)})

    assert proposal.calls == 0
    assert energy.calls == 0


def test_objective_rejects_non_dense_special_and_non_integer_targets() -> None:
    """Nested, sparse, quantized, non-tensor, bool, float, and complex targets raise TypeError."""
    model, proposal, energy = _build_model()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        ragged_nested = torch.nested.nested_tensor([[1, 5], [1, 5, 2]], dtype=torch.long)
        jagged_nested = torch.nested.nested_tensor(
            [[1, 5], [1, 5, 2]], dtype=torch.long, layout=torch.jagged
        )
        quant_2d = torch.quantize_per_tensor(torch.ones((2, 4)), 1.0, 0, torch.qint8)
        sparse_csr = torch.ones((2, 4), dtype=torch.long).to_sparse_csr()
    sparse_coo = torch.ones((2, 4), dtype=torch.long).to_sparse_coo()

    for non_dense in (
        None,
        [[1, 5, 2]],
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
                match=r"batch\['targets'\] must be a dense strided non-quantized torch\.Tensor\.",
            ):
                model.objective({"targets": non_dense})
        assert not caught

    for bad_dtype in (torch.bool, torch.float32, torch.float64, torch.complex64):
        with pytest.raises(
            TypeError,
            match=r"batch\['targets'\] must be an integer token tensor",
        ):
            model.objective({"targets": torch.ones((2, 4), dtype=bad_dtype)})

    assert proposal.calls == 0
    assert energy.calls == 0


def test_objective_missing_targets_key_raises_key_error() -> None:
    """Missing 'targets' key preserves standard KeyError behavior."""
    model, _, _ = _build_model()
    with pytest.raises(KeyError, match="targets"):
        model.objective({})


@pytest.mark.parametrize("use_coupled_sampling", [False, True])
@pytest.mark.parametrize("dtype", [torch.int64, torch.int32])
def test_objective_valid_batches_remain_finite_and_unchanged(
    use_coupled_sampling: bool,
    dtype: torch.dtype,
) -> None:
    """Valid integer 2D target batches return finite energies and expected shapes."""
    model, proposal, energy = _build_model(use_coupled_sampling=use_coupled_sampling)
    targets = torch.tensor([[1, 5, 6, 2, 0], [1, 6, 5, 2, 0]], dtype=dtype)

    outputs = model.objective({"targets": targets})
    expected_batch = 4 if use_coupled_sampling else 2
    assert outputs["logits"].shape == (expected_batch, 5, 8)
    assert outputs["targets"].shape == (expected_batch, 5)
    assert outputs["loss_mask"].shape == (expected_batch, 5)
    assert outputs["weight"].shape == (expected_batch, 1)
    assert outputs["energy_objective"].shape == (expected_batch, 1)
    assert torch.isfinite(outputs["positive_energy_mean"])
    assert torch.isfinite(outputs["negative_energy_mean"])
    assert proposal.calls == 1
    assert energy.calls >= 2


def test_validate_objective_targets_returns_same_tensor_and_preserves_module() -> None:
    """Direct validator returns the input tensor unchanged; QDiffusion __module__ stays public."""
    targets = torch.tensor([[1, 5, 2]], dtype=torch.long)
    assert validate_objective_targets(targets) is targets
    qdiff_mod = importlib.import_module("kaiwu.torch_plugin.qdiffusion")
    assert qdiff_mod.QDiffusion.__module__ == "kaiwu.torch_plugin.qdiffusion"
