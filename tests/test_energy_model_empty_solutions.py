# -*- coding: utf-8 -*-
# Copyright (C) 2022-2026 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for rejecting empty sampler outputs in EnergyModel."""

from __future__ import annotations

import importlib
import warnings

import numpy as np
import pytest
import torch
from torch import nn

from kaiwu.torch_plugin.quantum_ai._qdiffusion_energy import (
    resolve_expected_num_nodes,
    validate_sampled_hidden_states,
    validate_sampled_splits,
)
from kaiwu.torch_plugin.quantum_ai.qdiffusion import (
    EnergyModel,
    QDiffusion,
    QDiffusionConfig,
    SequenceTokenSpec,
)


class _SequenceSampler:
    """Deterministic stub sampler yielding preconfigured Ising solution arrays."""

    def __init__(self, responses: list[np.ndarray]) -> None:
        self._responses = responses
        self.calls = 0

    def solve(self, ising_matrix: np.ndarray) -> np.ndarray:
        """Return the configured solution matrix for the current call."""
        del ising_matrix
        response = self._responses[self.calls]
        self.calls += 1
        return response

    def reset(self, responses: list[np.ndarray]) -> None:
        """Replace configured responses and zero the call counter."""
        self._responses = responses
        self.calls = 0


class _DummyProposal(nn.Module):
    """Minimal proposal network for end-to-end QDiffusion energy tests."""

    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, vocab_size)

    def forward(self, input_ids: torch.Tensor, **kwargs) -> torch.Tensor:
        """Return token logits with the expected vocabulary width."""
        del kwargs
        return self.embedding(input_ids)


class _BMBackedEnergyModel(EnergyModel):
    """EnergyModel subclass that scores sequences through score_visible_logits."""

    def __init__(
        self,
        seq_len: int,
        bm_num_visible: int,
        bm_num_hidden: int,
        sampler,
    ) -> None:
        super().__init__(
            bm_num_visible=bm_num_visible,
            bm_num_hidden=bm_num_hidden,
            sampler=sampler,
        )
        self.proj = nn.Linear(seq_len, bm_num_visible)

    def score_conditioned(
        self,
        noisy_tokens: torch.Tensor,
        candidate_tokens: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Project candidate token ids into visible logits and score with the BM."""
        del noisy_tokens, attention_mask
        visible_logits = self.proj(candidate_tokens.to(self.proj.weight.dtype))
        return self.score_visible_logits(visible_logits)


class _CustomNoNumNodesBM(nn.Module):
    """Custom BM module lacking a ``num_nodes`` attribute for fallback tests."""

    def __init__(self, *, fail: bool = False) -> None:
        super().__init__()
        self.fail = fail

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        """Sum row features or raise RuntimeError when configured to fail."""
        if self.fail:
            raise RuntimeError("boom in custom energy_bm")
        return states.sum(dim=-1)


class _OverriddenSampleEnergyModel(EnergyModel):
    """EnergyModel subclass returning caller-supplied (full_states, split_sizes)."""

    def __init__(
        self,
        payload,
        *,
        bm_num_visible: int = 2,
        bm_num_hidden: int | None = 2,
        custom_bm: nn.Module | None = None,
    ) -> None:
        if custom_bm is not None:
            super().__init__(
                bm_num_visible=bm_num_visible,
                bm_num_hidden=bm_num_hidden,
                sampler=object(),
            )
            self.energy_bm = custom_bm
        else:
            super().__init__(
                bm_num_visible=bm_num_visible,
                bm_num_hidden=bm_num_hidden,
                sampler=object(),
            )
        self._payload = payload

    def set_payload(self, payload) -> None:
        """Update the payload returned by ``sample_hidden_state``."""
        self._payload = payload

    def sample_hidden_state(
        self,
        visible_state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the preconfigured (full_states, split_sizes) tuple."""
        del visible_state
        return self._payload


def _valid_ising_solutions(num_solutions: int, num_hidden: int) -> np.ndarray:
    """Create valid +-1 Ising rows of shape (num_solutions, num_hidden + 1)."""
    rows = np.ones((num_solutions, num_hidden + 1), dtype=np.float32)
    if num_solutions > 1:
        rows[1:, 0] = -1.0
    return rows


def _empty_ising_solutions(num_hidden: int) -> np.ndarray:
    """Create an empty 2D Ising solution array of shape (0, num_hidden + 1)."""
    return np.empty((0, num_hidden + 1), dtype=np.float32)


def test_sample_hidden_state_rejects_empty_single_solution() -> None:
    """An empty solution matrix for sample 0 raises RuntimeError immediately."""
    sampler = _SequenceSampler([_empty_ising_solutions(num_hidden=2)])
    model = EnergyModel(bm_num_visible=3, bm_num_hidden=2, sampler=sampler)
    visible_state = torch.full((1, 3), 0.5)

    with pytest.raises(
        RuntimeError, match="Sampler returned no solutions for visible sample 0."
    ):
        model.sample_hidden_state(visible_state)
    assert sampler.calls == 1


def test_sample_hidden_state_fails_fast_on_mid_batch_empty_solution() -> None:
    """An empty solution mid-batch raises RuntimeError with the failing index."""
    sampler = _SequenceSampler(
        [
            _valid_ising_solutions(2, num_hidden=2),
            _empty_ising_solutions(num_hidden=2),
            _valid_ising_solutions(2, num_hidden=2),
        ]
    )
    model = EnergyModel(bm_num_visible=3, bm_num_hidden=2, sampler=sampler)
    visible_state = torch.full((3, 3), 0.5)

    with pytest.raises(
        RuntimeError, match="Sampler returned no solutions for visible sample 1."
    ):
        model.sample_hidden_state(visible_state)
    assert sampler.calls == 2


def test_score_visible_logits_rejects_empty_solution_and_preserves_stats() -> None:
    """Empty sampler output never produces NaN scores or overwrites prior stats."""
    sampler = _SequenceSampler(
        [
            _valid_ising_solutions(2, num_hidden=2),
            _valid_ising_solutions(1, num_hidden=2),
            _valid_ising_solutions(2, num_hidden=2),
            _empty_ising_solutions(num_hidden=2),
        ]
    )
    model = EnergyModel(bm_num_visible=3, bm_num_hidden=2, sampler=sampler)
    logits = torch.zeros((2, 3), dtype=torch.float32)

    scores = model.score_visible_logits(logits)
    assert scores.shape == (2, 1)
    assert torch.isfinite(scores).all()
    prior_stats = {key: value.clone() for key, value in model.get_last_stats().items()}
    assert set(prior_stats) == {"sampling_mode", "visible_on_ratio", "hidden_on_ratio"}

    with pytest.raises(
        RuntimeError, match="Sampler returned no solutions for visible sample 1."
    ):
        model.score_visible_logits(logits)

    current_stats = model.get_last_stats()
    assert set(current_stats) == set(prior_stats)
    for key, expected in prior_stats.items():
        assert torch.equal(current_stats[key], expected)


def test_score_visible_logits_initial_failure_keeps_empty_stats() -> None:
    """Failing on the very first score call leaves diagnostics empty."""
    sampler = _SequenceSampler([_empty_ising_solutions(num_hidden=2)])
    model = EnergyModel(bm_num_visible=3, bm_num_hidden=2, sampler=sampler)

    with pytest.raises(
        RuntimeError, match="Sampler returned no solutions for visible sample 0."
    ):
        model.score_visible_logits(torch.zeros((1, 3)))
    assert not model.get_last_stats()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_score_visible_logits_valid_variable_splits_and_gradients(
    dtype: torch.dtype,
) -> None:
    """Valid variable-size sampler solutions preserve exact scores, stats, and grad."""
    responses = [
        _valid_ising_solutions(1, num_hidden=2),
        _valid_ising_solutions(3, num_hidden=2),
        _valid_ising_solutions(2, num_hidden=2),
    ]
    sampler = _SequenceSampler(responses)
    model = EnergyModel(bm_num_visible=3, bm_num_hidden=2, sampler=sampler).to(
        dtype=dtype
    )
    logits = torch.randn((3, 3), dtype=dtype, requires_grad=True)

    scores = model.score_visible_logits(logits)
    assert scores.shape == (3, 1)
    assert scores.dtype == dtype
    assert torch.isfinite(scores).all()

    stats = model.get_last_stats()
    assert set(stats) == {"sampling_mode", "visible_on_ratio", "hidden_on_ratio"}
    for stat_value in stats.values():
        assert torch.isfinite(stat_value).all()

    sampler.reset(responses)
    with torch.no_grad():
        full_states, split_sizes = model.sample_hidden_state(
            model.discretize_visible_state(logits.detach())
        )
        flat_energy = model.energy_bm(full_states).unsqueeze(-1)
        expected_scores = torch.stack(
            [part.mean(dim=0) for part in torch.split(flat_energy, split_sizes.tolist())],
            dim=0,
        )
    assert torch.allclose(scores.detach(), expected_scores)

    scores.sum().backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()

    with torch.inference_mode():
        sampler.reset([_valid_ising_solutions(2, num_hidden=2)])
        inf_scores = model.score_visible_logits(torch.zeros((1, 3), dtype=dtype))
        assert inf_scores.shape == (1, 1)
        assert torch.isfinite(inf_scores).all()


def test_qdiffusion_energy_and_objective_reject_empty_sampler_solutions() -> None:
    """Empty sampler outputs raise RuntimeError instead of NaN in QDiffusion APIs."""
    token_spec = SequenceTokenSpec(pad_id=0, bos_id=1, eos_id=2, mask_id=3, x_id=4)
    config = QDiffusionConfig(
        num_diffusion_timesteps=4,
        num_candidates=1,
        disable_resample=True,
    )
    targets = torch.tensor([[1, 5, 6, 2], [1, 6, 5, 2]], dtype=torch.long)

    valid_sampler = _SequenceSampler(
        [_valid_ising_solutions(2, num_hidden=2) for _ in range(6)]
    )
    valid_energy = _BMBackedEnergyModel(
        seq_len=4, bm_num_visible=3, bm_num_hidden=2, sampler=valid_sampler
    )
    qdiff_valid = QDiffusion(
        proposal_model=_DummyProposal(vocab_size=8),
        energy_model=valid_energy,
        token_spec=token_spec,
        config=config,
    )
    energies = qdiff_valid.energy(targets, targets)
    assert energies.shape == (2, 1)
    assert torch.isfinite(energies).all()
    obj = qdiff_valid.objective({"targets": targets})
    assert torch.isfinite(obj["positive_energy_mean"])
    assert torch.isfinite(obj["negative_energy_mean"])

    failing_sampler = _SequenceSampler([_empty_ising_solutions(num_hidden=2)])
    failing_energy = _BMBackedEnergyModel(
        seq_len=4,
        bm_num_visible=3,
        bm_num_hidden=2,
        sampler=failing_sampler,
    )
    qdiff_failing = QDiffusion(
        proposal_model=_DummyProposal(vocab_size=8),
        energy_model=failing_energy,
        token_spec=token_spec,
        config=config,
    )
    with pytest.raises(
        RuntimeError, match="Sampler returned no solutions for visible sample 0."
    ):
        qdiff_failing.energy(targets, targets)

    failing_sampler.reset([_empty_ising_solutions(num_hidden=2)])
    with pytest.raises(
        RuntimeError, match="Sampler returned no solutions for visible sample 0."
    ):
        qdiff_failing.objective({"targets": targets})


def test_overridden_sample_hidden_state_empty_or_invalid_splits_rejected() -> None:
    """score_visible_logits rejects zero/negative/empty-hidden splits and keeps stats atomic."""
    valid_states = torch.zeros((2, 4), dtype=torch.float32)

    zero_split_model = _OverriddenSampleEnergyModel(
        (valid_states, torch.tensor([2, 0], dtype=torch.long))
    )
    with pytest.raises(
        RuntimeError, match="Sampler returned no solutions for visible sample 1."
    ):
        zero_split_model.score_visible_logits(torch.zeros((2, 2)))
    assert not zero_split_model.get_last_stats()

    neg_split_model = _OverriddenSampleEnergyModel(
        (valid_states, torch.tensor([3, -1], dtype=torch.long))
    )
    with pytest.raises(
        RuntimeError, match="Invalid negative split size -1 for visible sample 1."
    ):
        neg_split_model.score_visible_logits(torch.zeros((2, 2)))

    custom_bm_with_dims = _OverriddenSampleEnergyModel(
        (torch.zeros((2, 3), dtype=torch.float32), torch.tensor([1, 1], dtype=torch.long)),
        bm_num_visible=3,
        bm_num_hidden=2,
        custom_bm=_CustomNoNumNodesBM(),
    )
    assert resolve_expected_num_nodes(custom_bm_with_dims) == 5
    with pytest.raises(
        RuntimeError, match="returned states with width 3, expected 5."
    ):
        custom_bm_with_dims.score_visible_logits(torch.zeros((2, 3)))
    assert not custom_bm_with_dims.get_last_stats()

    custom_bm_no_hidden = _OverriddenSampleEnergyModel(
        (torch.zeros((2, 2), dtype=torch.float32), torch.tensor([1, 1], dtype=torch.long)),
        bm_num_visible=2,
        bm_num_hidden=None,
        custom_bm=_CustomNoNumNodesBM(),
    )
    assert resolve_expected_num_nodes(custom_bm_no_hidden) is None
    with pytest.raises(
        RuntimeError,
        match=r"expected more than bm_num_visible \(2\) columns",
    ):
        custom_bm_no_hidden.score_visible_logits(torch.zeros((2, 2)))
    assert not custom_bm_no_hidden.get_last_stats()

    custom_bm_no_hidden.set_payload(
        (valid_states, torch.tensor([1, 1], dtype=torch.long))
    )
    custom_scores = custom_bm_no_hidden.score_visible_logits(torch.zeros((2, 2)))
    assert custom_scores.shape == (2, 1)
    assert torch.isfinite(custom_scores).all()
    prior_stats = {
        key: value.clone() for key, value in custom_bm_no_hidden.get_last_stats().items()
    }
    for value in prior_stats.values():
        assert torch.isfinite(value).all()

    custom_bm_no_hidden.energy_bm = _CustomNoNumNodesBM(fail=True)
    custom_bm_no_hidden.set_payload(
        (torch.ones((2, 4), dtype=torch.float32), torch.tensor([1, 1], dtype=torch.long))
    )
    with pytest.raises(RuntimeError, match="boom in custom energy_bm"):
        custom_bm_no_hidden.score_visible_logits(torch.zeros((2, 2)))
    for key, expected in prior_stats.items():
        assert torch.equal(custom_bm_no_hidden.get_last_stats()[key], expected)

    custom_bm_no_hidden.energy_bm = _CustomNoNumNodesBM(fail=False)
    custom_bm_no_hidden.set_payload(
        (torch.empty((0, 4), dtype=torch.float32), torch.empty((0,), dtype=torch.long))
    )
    with pytest.raises(RuntimeError):
        custom_bm_no_hidden.score_visible_logits(torch.empty((0, 2)))
    for key, expected in prior_stats.items():
        assert torch.equal(custom_bm_no_hidden.get_last_stats()[key], expected)


def test_validate_sampled_hidden_states_edge_cases() -> None:
    """Direct validation helper rejects special layouts, bad dtypes, empty rows, and widths."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        ragged_nested = torch.nested.nested_tensor([[0.0, 1.0], [1.0, 0.0, 1.0]])
        jagged_nested = torch.nested.nested_tensor(
            [[0.0, 1.0], [1.0, 0.0, 1.0]], layout=torch.jagged
        )
        quant_2d = torch.quantize_per_tensor(torch.zeros((2, 4)), 1.0, 0, torch.quint8)
    sparse_2d = torch.zeros((2, 4)).to_sparse_coo()
    bool_2d = torch.zeros((2, 4), dtype=torch.bool)
    complex_2d = torch.zeros((2, 4), dtype=torch.complex64)

    for bad_states in (
        None,
        ragged_nested,
        jagged_nested,
        sparse_2d,
        quant_2d,
        bool_2d,
        complex_2d,
    ):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises(
                RuntimeError, match="expected a dense 2D real-valued torch.Tensor"
            ):
                validate_sampled_hidden_states(bad_states, 0, expected_num_nodes=4)
        assert not caught

    with pytest.raises(RuntimeError, match=r"expected a 2D tensor, got shape \(4,\)"):
        validate_sampled_hidden_states(torch.zeros(4), 0, expected_num_nodes=4)

    with pytest.raises(
        RuntimeError, match="Sampler returned no solutions for visible sample 2."
    ):
        validate_sampled_hidden_states(torch.empty((0, 4)), 2, expected_num_nodes=4)

    with pytest.raises(
        RuntimeError,
        match="Sampler returned hidden states with width 3 for visible sample 1, expected 4.",
    ):
        validate_sampled_hidden_states(
            torch.zeros((2, 3)), 1, expected_num_nodes=np.int64(4)
        )

    validate_sampled_hidden_states(
        torch.zeros((2, 4)), 0, expected_num_nodes=np.int64(4)
    )
    validate_sampled_hidden_states(torch.zeros((2, 3)), 0, expected_num_nodes=None)
    validate_sampled_hidden_states(torch.zeros((2, 3)), 0, expected_num_nodes=True)


def test_validate_sampled_splits_edge_cases() -> None:
    """Direct split validator enforces dense real states, dense integer splits, and widths."""
    states = torch.zeros((3, 4))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        ragged_nested = torch.nested.nested_tensor([[0.0, 1.0], [1.0, 0.0, 1.0]])
        quant_2d = torch.quantize_per_tensor(states, 1.0, 0, torch.quint8)
        quant_1d = torch.quantize_per_tensor(torch.tensor([3.0]), 1.0, 0, torch.qint8)
    sparse_2d = states.to_sparse_coo()
    sparse_1d = torch.tensor([3], dtype=torch.long).to_sparse_coo()

    for bad_full in (
        "bad",
        torch.zeros(4),
        ragged_nested,
        sparse_2d,
        quant_2d,
        torch.zeros((3, 4), dtype=torch.bool),
        torch.zeros((3, 4), dtype=torch.complex64),
    ):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises(
                RuntimeError, match="dense 2D real-valued torch.Tensor of full states"
            ):
                validate_sampled_splits(bad_full, torch.tensor([3]), 1, expected_num_nodes=4)
        assert not caught

    for bad_splits in (
        [3],
        torch.tensor([[3]]),
        ragged_nested,
        sparse_1d,
        quant_1d,
        torch.tensor([True]),
        torch.tensor([3.0]),
        torch.tensor([3 + 0j]),
    ):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises(
                RuntimeError, match="dense 1D integer torch.Tensor of split sizes"
            ):
                validate_sampled_splits(states, bad_splits, 1, expected_num_nodes=4)
        assert not caught

    with pytest.raises(RuntimeError, match="returned 1 split sizes for 2 visible samples"):
        validate_sampled_splits(states, torch.tensor([3]), 2, expected_num_nodes=4)

    with pytest.raises(
        RuntimeError, match="Sampler returned no solutions for visible sample 1."
    ):
        validate_sampled_splits(states, torch.tensor([3, 0]), 2, expected_num_nodes=4)

    with pytest.raises(
        RuntimeError, match="Invalid negative split size -1 for visible sample 0."
    ):
        validate_sampled_splits(states, torch.tensor([-1, 4]), 2, expected_num_nodes=4)

    with pytest.raises(
        RuntimeError, match="returned 3 rows, expected 4 from split_sizes"
    ):
        validate_sampled_splits(states, torch.tensor([2, 2]), 2, expected_num_nodes=4)

    with pytest.raises(
        RuntimeError, match="returned states with width 4, expected 5."
    ):
        validate_sampled_splits(
            states, torch.tensor([1, 2]), 2, expected_num_nodes=np.int64(5)
        )

    with pytest.raises(
        RuntimeError, match=r"expected more than bm_num_visible \(4\) columns"
    ):
        validate_sampled_splits(
            states, torch.tensor([1, 2]), 2, expected_num_nodes=None, bm_num_visible=4
        )

    assert validate_sampled_splits(
        states,
        torch.tensor([1, 2]),
        2,
        expected_num_nodes=np.int64(4),
        bm_num_visible=2,
    ) == [1, 2]
    assert validate_sampled_splits(
        states, torch.tensor([3]), 1, expected_num_nodes=None, bm_num_visible=None
    ) == [3]


def test_energy_model_public_module_identity_preserved() -> None:
    """EnergyModel remains defined on the public qdiffusion module path."""
    qdiff_mod = importlib.import_module("kaiwu.torch_plugin.qdiffusion")
    assert qdiff_mod.EnergyModel.__module__ == "kaiwu.torch_plugin.qdiffusion"
