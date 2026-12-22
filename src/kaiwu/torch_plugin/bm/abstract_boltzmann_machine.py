# -*- coding: utf-8 -*-
# Copyright (C) 2022-2025 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0


"""Abstract base class for Boltzmann Machines."""
import numbers
from typing import Optional

import torch

from ..usage_stats import kpp_caller_context


def _validate_state_batch(
    states: torch.Tensor,
    name: str,
    expected_width: Optional[int],
) -> None:
    """Validate a 2-D non-empty Boltzmann machine state batch.

    Args:
        states: Candidate state tensor of shape ``(batch_size, num_units)``.
        name: Argument name included in error messages.
        expected_width: Expected number of units, or ``None`` when the subclass
            does not expose a node count.

    Raises:
        TypeError: If ``states`` is not a ``torch.Tensor``.
        ValueError: If ``states`` is sparse, nested, quantized, non-real, not
            2-D, empty, or does not match ``expected_width``.
    """
    if not isinstance(states, torch.Tensor):
        raise TypeError(
            f"{name} must be a torch.Tensor, got {type(states).__name__}"
        )
    if states.is_nested or states.layout != torch.strided or states.is_quantized:
        raise ValueError(
            f"{name} must be a dense unquantized strided torch.Tensor"
        )
    if states.dtype == torch.bool or states.is_complex():
        raise ValueError(
            f"{name} must have a real numeric dtype, got {states.dtype}"
        )
    if states.ndim != 2:
        expected_desc = (
            f"(batch_size, {expected_width})"
            if expected_width is not None
            else "(batch_size, num_units)"
        )
        raise ValueError(
            f"{name} must be a 2-D tensor with shape {expected_desc}, "
            f"got shape {tuple(states.shape)}"
        )
    if expected_width is not None:
        if states.shape[1] != expected_width:
            raise ValueError(
                f"{name} must have width {expected_width} (matching num_nodes), "
                f"got shape {tuple(states.shape)}"
            )
    elif states.shape[1] == 0:
        raise ValueError(
            f"{name} must have at least one state unit, "
            f"got shape {tuple(states.shape)}"
        )
    if states.shape[0] == 0:
        raise ValueError(
            f"{name} must contain at least one sample, "
            f"got shape {tuple(states.shape)}"
        )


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

    def _expected_num_nodes(self) -> Optional[int]:
        """Return the expected state width declared by the subclass, if any.

        Raises:
            ValueError: If declared ``num_nodes`` or ``num_visible`` /
                ``num_hidden`` counts are non-positive.
        """
        num_nodes = getattr(self, "num_nodes", None)
        if isinstance(num_nodes, numbers.Integral) and not isinstance(num_nodes, bool):
            width = int(num_nodes)
            if width <= 0:
                raise ValueError(
                    f"Expected a positive num_nodes on {type(self).__name__}, "
                    f"got {width}"
                )
            return width
        num_visible = getattr(self, "num_visible", None)
        num_hidden = getattr(self, "num_hidden", None)
        if (
            isinstance(num_visible, numbers.Integral)
            and not isinstance(num_visible, bool)
            and isinstance(num_hidden, numbers.Integral)
            and not isinstance(num_hidden, bool)
        ):
            visible = int(num_visible)
            hidden = int(num_hidden)
            if visible <= 0 or hidden <= 0:
                raise ValueError(
                    f"Expected positive num_visible and num_hidden on "
                    f"{type(self).__name__}, got num_visible={visible}, "
                    f"num_hidden={hidden}"
                )
            return visible + hidden
        return None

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

        Raises:
            TypeError: If ``s_positive`` or ``s_negative`` is not a ``torch.Tensor``.
            ValueError: If either state batch is not a non-empty 2-D dense real
                tensor matching the model's state width.
        """
        expected_width = self._expected_num_nodes()
        _validate_state_batch(s_positive, "s_positive", expected_width)
        _validate_state_batch(s_negative, "s_negative", expected_width)
        if expected_width is None and s_positive.shape[1] != s_negative.shape[1]:
            raise ValueError(
                "s_positive and s_negative must have the same state width, "
                f"got {s_positive.shape[1]} and {s_negative.shape[1]}"
            )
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
