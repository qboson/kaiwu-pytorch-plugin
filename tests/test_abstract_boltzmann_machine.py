# -*- coding: utf-8 -*-
# Copyright (C) 2022-2025 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for ``kaiwu.torch_plugin.bm.abstract_boltzmann_machine``."""

from contextlib import contextmanager
import threading
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch import nn

from kaiwu.torch_plugin import usage_stats
from kaiwu.torch_plugin.bm.abstract_boltzmann_machine import AbstractBoltzmannMachine


class _MinimalBM(AbstractBoltzmannMachine):
    """Minimal concrete Boltzmann machine for exercising base class behavior."""

    def __init__(self, num_units: int, device=None, dtype=torch.float32) -> None:
        super().__init__(device=device)
        self.linear_bias = nn.Parameter(
            torch.zeros(num_units, device=self.device, dtype=dtype)
        )
        self.quadratic_coef = nn.Parameter(
            torch.zeros(num_units, num_units, device=self.device, dtype=dtype)
        )
        self.direct_to_calls: list[tuple[tuple, dict]] = []

    def to(self, *args, **kwargs):
        self.direct_to_calls.append((args, kwargs))
        return super().to(*args, **kwargs)

    def forward(self, s_all: torch.Tensor) -> torch.Tensor:
        sym = 0.5 * (self.quadratic_coef + self.quadratic_coef.t())
        quad = torch.einsum("bi,ij,bj->b", s_all, sym, s_all)
        return -(s_all @ self.linear_bias) - quad

    def _to_ising_matrix(self):
        n = self.linear_bias.numel()
        return np.eye(n + 1, dtype=np.float32)


class _RecordingSampler:
    """Mock sampler returning caller-specified spins and recording input matrices."""

    def __init__(self, spins: np.ndarray, raise_exc: Exception | None = None) -> None:
        self._spins = spins
        self._raise_exc = raise_exc
        self.received_matrices: list[np.ndarray] = []
        self.observed_caller_source = None

    def solve(self, ising_mat):
        self.received_matrices.append(np.array(ising_mat, copy=True))
        ctx = usage_stats._kpp_caller_context
        if ctx is not None:
            self.observed_caller_source = getattr(ctx, "source", None)
        if self._raise_exc is not None:
            raise self._raise_exc
        return self._spins.copy()


class TestAbstractBoltzmannMachineContracts:
    """Base-class defaults, device tracking, and abstract method contracts."""

    def test_init_uses_explicit_and_default_device(self):
        explicit = torch.device("cpu")
        bm_explicit = AbstractBoltzmannMachine(device=explicit)
        assert bm_explicit.device == explicit

        bm_default = AbstractBoltzmannMachine()
        expected = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        assert bm_default.device == expected

    def test_to_ising_matrix_and_get_ising_matrix_raise_not_implemented(self):
        bm = AbstractBoltzmannMachine(device=torch.device("cpu"))
        with pytest.raises(NotImplementedError):
            bm._to_ising_matrix()
        with pytest.raises(NotImplementedError):
            bm.get_ising_matrix()

    def test_base_forward_returns_none(self):
        bm = AbstractBoltzmannMachine(device=torch.device("cpu"))
        assert bm.forward(torch.zeros(2, 3)) is None

    def test_get_ising_matrix_delegates_to_subclass(self):
        bm = _MinimalBM(num_units=3, device=torch.device("cpu"))
        mat = bm.get_ising_matrix()
        assert mat.shape == (4, 4)
        np.testing.assert_array_equal(mat, np.eye(4, dtype=np.float32))

    def test_apply_syncs_device_for_nested_module_move(self):
        parent = nn.Module()
        parent.bm = _MinimalBM(num_units=3, device=torch.device("cpu"))

        parent.to(torch.device("meta"))

        # nn.Module.to moves children via _apply without invoking child .to().
        assert parent.bm.direct_to_calls == []
        assert parent.bm.device == torch.device("meta")
        assert parent.bm.linear_bias.device == torch.device("meta")
        assert parent.bm.quadratic_coef.device == torch.device("meta")

    def test_apply_without_parameters_keeps_device_unchanged(self):
        bm = AbstractBoltzmannMachine(device=torch.device("cpu"))
        bm._apply(lambda t: t.to(torch.device("meta")))
        assert bm.device == torch.device("cpu")

    def test_dtype_only_move_preserves_device(self):
        bm = _MinimalBM(num_units=3, device=torch.device("cpu"))
        bm.to(dtype=torch.float64)
        assert bm.linear_bias.dtype == torch.float64
        assert bm.quadratic_coef.dtype == torch.float64
        assert bm.device == torch.device("cpu")


class TestObjective:
    """Numerical and autograd gradcheck verification for objective()."""

    def test_objective_matches_mean_energy_difference_across_batch_sizes(self):
        torch.manual_seed(42)
        bm = _MinimalBM(num_units=4, device=torch.device("cpu"), dtype=torch.float64)
        with torch.no_grad():
            bm.linear_bias.copy_(torch.randn(4, dtype=torch.float64))
            bm.quadratic_coef.copy_(torch.randn(4, 4, dtype=torch.float64) * 0.25)

        s_pos = torch.tensor(
            [[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 1.0, 1.0]], dtype=torch.float64
        )
        s_neg = torch.tensor(
            [
                [0.0, 0.0, 0.0, 1.0],
                [1.0, 1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 1.0],
            ],
            dtype=torch.float64,
        )

        obj = bm.objective(s_pos, s_neg)
        expected = bm(s_pos).mean() - bm(s_neg).mean()
        assert obj.ndim == 0
        torch.testing.assert_close(obj, expected, atol=1e-12, rtol=1e-12)

    def test_objective_passes_float64_gradcheck(self):
        torch.manual_seed(123)
        bm = _MinimalBM(num_units=3, device=torch.device("cpu"), dtype=torch.float64)
        with torch.no_grad():
            bm.linear_bias.copy_(torch.randn(3, dtype=torch.float64) * 0.3)
            bm.quadratic_coef.copy_(torch.randn(3, 3, dtype=torch.float64) * 0.2)

        s_pos = torch.tensor(
            [[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]], dtype=torch.float64
        )
        s_neg = torch.tensor(
            [[0.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64
        )

        class _DiffBM(AbstractBoltzmannMachine):
            def __init__(self, bias, quad):
                super().__init__(device=torch.device("cpu"))
                self._bias = bias
                self._quad = quad

            def forward(self, s_all: torch.Tensor) -> torch.Tensor:
                sym = 0.5 * (self._quad + self._quad.t())
                quad = torch.einsum("bi,ij,bj->b", s_all, sym, s_all)
                return -(s_all @ self._bias) - quad

        def fn(bias, quad):
            return _DiffBM(bias, quad).objective(s_pos, s_neg)

        assert torch.autograd.gradcheck(
            fn,
            (bm.linear_bias.detach().clone().requires_grad_(True),
             bm.quadratic_coef.detach().clone().requires_grad_(True)),
            eps=1e-6,
            atol=1e-6,
        )

        # Also check gradients w.r.t. s_positive and s_negative directly through bm.objective.
        s_pos_req = s_pos.clone().requires_grad_(True)
        s_neg_req = s_neg.clone().requires_grad_(True)
        assert torch.autograd.gradcheck(
            lambda sp, sn: bm.objective(sp, sn),
            (s_pos_req, s_neg_req),
            eps=1e-6,
            atol=1e-6,
        )


class TestSample:
    """Gauge-normalization invariance and kpp_caller_context execution checks."""

    def test_sample_auxiliary_spin_gauge_invariance(self):
        bm = _MinimalBM(num_units=3, device=torch.device("cpu"))
        raw_spins = np.array(
            [
                [1.0, -1.0, 1.0, 1.0],
                [-1.0, 1.0, -1.0, -1.0],
                [-1.0, -1.0, 1.0, -1.0],
                [1.0, 1.0, -1.0, 1.0],
            ],
            dtype=np.float32,
        )

        sampler_orig = _RecordingSampler(raw_spins)
        sampler_flipped = _RecordingSampler(-raw_spins)

        out_orig = bm.sample(sampler_orig)
        out_flipped = bm.sample(sampler_flipped)

        expected = torch.tensor(
            [
                [1.0, 0.0, 1.0],
                [1.0, 0.0, 1.0],
                [1.0, 1.0, 0.0],
                [1.0, 1.0, 0.0],
            ],
            dtype=torch.float32,
        )

        assert out_orig.dtype == torch.float32
        assert out_orig.device == bm.device
        torch.testing.assert_close(out_orig, expected)
        torch.testing.assert_close(out_flipped, out_orig)
        assert torch.equal(out_orig[0], out_orig[1])
        assert torch.equal(out_orig[2], out_orig[3])
        assert len(sampler_orig.received_matrices) == 1
        np.testing.assert_array_equal(
            sampler_orig.received_matrices[0], bm.get_ising_matrix()
        )

    def test_sample_enters_and_exits_kpp_caller_context(self):
        bm = _MinimalBM(num_units=2, device=torch.device("cpu"))
        events: list[str] = []

        @contextmanager
        def tracking_context():
            events.append("enter")
            try:
                yield
            finally:
                events.append("exit")

        spins = np.array([[1.0, -1.0, 1.0]], dtype=np.float32)

        class _EventSampler:
            def solve(self, _ising_mat):
                events.append("solve")
                return spins

        with patch(
            "kaiwu.torch_plugin.bm.abstract_boltzmann_machine.kpp_caller_context",
            tracking_context,
        ):
            result = bm.sample(_EventSampler())

        assert events == ["enter", "solve", "exit"]
        torch.testing.assert_close(result, torch.tensor([[1.0, 0.0]], dtype=torch.float32))

    def test_sample_exits_kpp_caller_context_on_solver_error(self):
        bm = _MinimalBM(num_units=2, device=torch.device("cpu"))
        events: list[str] = []

        @contextmanager
        def tracking_context():
            events.append("enter")
            try:
                yield
            finally:
                events.append("exit")

        sampler = _RecordingSampler(
            np.ones((1, 3), dtype=np.float32), raise_exc=RuntimeError("solver failure")
        )

        with patch(
            "kaiwu.torch_plugin.bm.abstract_boltzmann_machine.kpp_caller_context",
            tracking_context,
        ):
            with pytest.raises(RuntimeError, match="solver failure"):
                bm.sample(sampler)

        assert events == ["enter", "exit"]

    def test_sample_sets_and_restores_caller_context_source(self):
        fake_ctx = threading.local()
        fake_ctx.source = "outer"
        bm = _MinimalBM(num_units=2, device=torch.device("cpu"))
        sampler = _RecordingSampler(np.array([[1.0, 1.0, 1.0]], dtype=np.float32))
        usage_stats.enable_usage_stats()
        try:
            with patch.object(usage_stats, "_kpp_caller_context", fake_ctx):
                bm.sample(sampler)
            assert sampler.observed_caller_source == "kpp"
            assert fake_ctx.source == "outer"
        finally:
            usage_stats._STATS_ENABLED = None
            usage_stats._ENV_STATS_CACHE = None
