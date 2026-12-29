# -*- coding: utf-8 -*-
# Copyright (C) 2022-2025 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0


"""Abstract base class for Boltzmann Machines."""
import math
from numbers import Real

import torch

from ..usage_stats import kpp_caller_context


class AbstractBoltzmannMachine(torch.nn.Module):
    """Abstract base class for Boltzmann Machines.

    Args:
        device (torch.device, optional): Device for tensor construction.
    """

    def __init__(self, device=None) -> None:
        super().__init__()
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device

    def _apply(self, fn, recurse=True):
        """Applies ``fn`` to parameters and keeps ``self.device`` in sync.

        ``nn.Module`` moves child modules through ``_apply`` without calling a
        child's ``.to()`` override, so a Boltzmann machine nested inside
        another module would otherwise keep a stale plain-attribute device
        after its parameters were moved. Syncing here covers every move path:
        direct ``.to()``/``.cpu()`` calls and moves initiated by parent
        modules.

        Args:
            fn: Function applied to each parameter and buffer.
            recurse: Whether to recurse into child modules.

        Returns:
            AbstractBoltzmannMachine: The moved module.
        """
        module = super()._apply(fn, recurse)
        parameter = next(self.parameters(), None)
        if parameter is not None:
            self.device = parameter.device
        return module

    def forward(self, s_all: torch.Tensor) -> torch.Tensor:
        """Computes the Hamiltonian.

        Args:
            s_all (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Hamiltonian.
        """

    def get_ising_matrix(self):
        """Converts the model to Ising format.

        Returns:
            torch.Tensor: Ising matrix.
        """
        return self._to_ising_matrix()

    def _to_ising_matrix(self):
        """Converts the model to Ising format.

        Returns:
            torch.Tensor: Ising matrix.

        Raises:
            NotImplementedError: If not implemented in subclass.
        """
        raise NotImplementedError("Subclasses must implement _ising method")

    def objective(
        self,
        s_positive: torch.Tensor,
        s_negative: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the difference between positive- and negative-phase mean energies.

        With the supplied states held fixed, the model-parameter gradient
        estimates the negative log-likelihood gradient when the positive
        states follow the data-conditioned distribution and the negative
        states follow the model distribution.

        Args:
            s_positive (torch.Tensor): Full states with observed units clamped
                to data and hidden units drawn conditionally. Shape
                (positive_batch_size, num_units).
            s_negative (torch.Tensor): Full states drawn from the model
                without clamping. Shape (negative_batch_size, num_units).

        Returns:
            torch.Tensor: Scalar difference between data and model average energy.
        """
        return self(s_positive).mean() - self(s_negative).mean()

    def sample(self, sampler) -> torch.Tensor:
        """Samples from the Boltzmann Machine.

        Args:
            sampler (kaiwu.core.OptimizerBase): Optimizer used for sampling from the model.
                The sampler can be kaiwuSDK's CIM or other solvers.

        Returns:
            torch.Tensor: Spins sampled from the model.
        """
        ising_mat = self.get_ising_matrix()

        # kpp stats: set _caller_context so kaiwu @track_data decorator
        # prefixes alg_name ('sa' -> 'kpp_sa') and CIM tasks carry
        # task_source_detail.
        with kpp_caller_context():
            solution = sampler.solve(ising_mat)

        solution = (solution[:, :-1] * solution[:, [-1]] + 1) / 2
        solution = torch.FloatTensor(solution)
        solution = solution.to(self.device)

        return solution

    @staticmethod
    def _validate_clip_range(name: str, bounds) -> tuple[float, float]:
        """Validate a ``(low, high)`` parameter clipping interval.

        Args:
            name (str): Parameter name included in error messages.
            bounds (Sequence[float]): Two-element ``(low, high)`` range with
                ``low <= high`` (degenerate ``low == high`` intervals are allowed).

        Returns:
            tuple[float, float]: Validated ``(low, high)`` bounds as floats.

        Raises:
            ValueError: If ``bounds`` is not a two-element numeric interval,
                contains booleans or NaN, or has ``low > high``.
        """
        if isinstance(bounds, (str, bytes)):
            raise ValueError(f"{name} must be a 2-element (low, high) numeric range")
        try:
            items = list(bounds)
        except TypeError as exc:
            raise ValueError(
                f"{name} must be a 2-element (low, high) numeric range"
            ) from exc
        if len(items) != 2:
            raise ValueError(
                f"{name} must have length 2 as (low, high), got length {len(items)}"
            )
        low_raw, high_raw = items
        if (
            isinstance(low_raw, bool)
            or isinstance(high_raw, bool)
            or not isinstance(low_raw, Real)
            or not isinstance(high_raw, Real)
        ):
            raise ValueError(
                f"{name} bounds must be real numbers (not bool), got {bounds!r}"
            )
        low, high = float(low_raw), float(high_raw)
        if math.isnan(low) or math.isnan(high):
            raise ValueError(f"{name} bounds must not be NaN, got {bounds!r}")
        if low > high:
            raise ValueError(
                f"{name} must satisfy low <= high, got ({low}, {high})"
            )
        return low, high
