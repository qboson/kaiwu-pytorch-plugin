# -*- coding: utf-8 -*-
# Copyright (C) 2022-2026 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Equilibrium propagation on layered ``+-1`` spins solved by Kaiwu optimizers.

Every non-input unit is a spin in ``{-1, +1}``. Layer ``l`` drives its spins
from the previous layer (the clamped input for the first layer) through a
linear map ``D_l``, so the free energy is

``E = -sum_l (s^l)^T (D_l(s^{l-1}) + b^l)``.

The nudged phase minimises ``E + beta * 1/2 ||s^L - y||^2`` with ``y`` in
``{-1, +1}``. For spins that cost equals ``n_out - y^T s^L``, so both phases
are Ising problems. The model writes the Ising matrix directly and hands it to
a caller-supplied Kaiwu optimizer, as the Boltzmann machines do.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any


import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .usage_stats import kpp_caller_context


class EPLinear(nn.Module):
    """Fully connected layer: ``D(s) = s @ weight``.

    Args:
        in_features: Width of the previous layer.
        out_features: Number of spins in this layer.
        device: Parameter device. Defaults to CPU.
        dtype: Parameter dtype.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        limit = 1.0 / math.sqrt(self.in_features)
        self.weight = nn.Parameter(
            torch.empty(self.in_features, self.out_features, dtype=dtype, device=device)
            .uniform_(-limit, limit)
        )
        self.bias = nn.Parameter(torch.zeros(self.out_features, dtype=dtype, device=device))

    def drive(self, previous: torch.Tensor) -> torch.Tensor:
        """Return ``previous @ weight`` for rows of shape ``(B, in_features)``."""
        return previous @ self.weight

    def forward(self, previous: torch.Tensor) -> torch.Tensor:
        """Compute the drive. Same as :meth:`drive`."""
        return self.drive(previous)

    def coupling(self) -> torch.Tensor:
        """Return the ``(in_features, out_features)`` matrix of :meth:`drive`."""
        return self.weight

    def bias_vector(self) -> torch.Tensor:
        """Return the bias of every spin in this layer."""
        return self.bias


class EPConv2d(nn.Module):
    """Convolutional layer over a ``(channels, height, width)`` previous layer.

    Spins are laid out like the flattened output of ``F.conv2d``. Each output
    channel has one bias shared by all of its positions.

    Args:
        in_shape: ``(channels, height, width)`` of the
            previous layer.
        out_channels: Number of output channels.
        kernel_size: Side of the square kernel.
        stride: Convolution stride.
        padding: Zero padding on each side.
        device: Parameter device. Defaults to CPU.
        dtype: Parameter dtype.

    Raises:
        ValueError: If the kernel does not fit the padded input.
    """

    def __init__(
        self,
        in_shape: Sequence[int],
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.in_shape = tuple(int(size) for size in in_shape)
        self.stride = int(stride)
        self.padding = int(padding)
        channels, height, width = self.in_shape
        out_height = (height + 2 * self.padding - int(kernel_size)) // self.stride + 1
        out_width = (width + 2 * self.padding - int(kernel_size)) // self.stride + 1
        if out_height <= 0 or out_width <= 0:
            raise ValueError(f"kernel {kernel_size} does not fit input {self.in_shape}")
        self.out_shape = (int(out_channels), out_height, out_width)
        self.in_features = channels * height * width
        self.out_features = int(out_channels) * out_height * out_width
        limit = 1.0 / math.sqrt(channels * int(kernel_size) ** 2)
        self.weight = nn.Parameter(
            torch.empty(
                int(out_channels),
                channels,
                int(kernel_size),
                int(kernel_size),
                dtype=dtype,
                device=device,
            ).uniform_(-limit, limit)
        )
        self.bias = nn.Parameter(torch.zeros(int(out_channels), dtype=dtype, device=device))

    def drive(self, previous: torch.Tensor) -> torch.Tensor:
        """Convolve rows of shape ``(B, in_features)`` and flatten the result."""
        images = previous.reshape(-1, *self.in_shape)
        output = F.conv2d(images, self.weight, stride=self.stride, padding=self.padding)
        return output.reshape(images.shape[0], self.out_features)

    def forward(self, previous: torch.Tensor) -> torch.Tensor:
        """Compute the drive. Same as :meth:`drive`."""
        return self.drive(previous)

    def coupling(self) -> torch.Tensor:
        """Return the ``(in_features, out_features)`` matrix of :meth:`drive`.

        The convolution is linear, so applying it to the identity basis gives
        its dense matrix.
        """
        basis = torch.eye(self.in_features, dtype=self.weight.dtype, device=self.weight.device)
        return self.drive(basis)

    def bias_vector(self) -> torch.Tensor:
        """Return the bias of every spin, one value per output position."""
        positions = self.out_shape[1] * self.out_shape[2]
        return self.bias.repeat_interleave(positions)


class EquilibriumPropagation(nn.Module):
    """Equilibrium-propagation network built from a stack of layers.

    Args:
        layers: :class:`EPLinear` or
            :class:`EPConv2d` layers from the input through the output.
        layer_sizes: Widths from the input through the
            output. Builds one :class:`EPLinear` per pair when ``layers`` is not
            given.
        device: Device of layers built from
            ``layer_sizes``.
        dtype: Dtype of layers built from ``layer_sizes``.

    Raises:
        ValueError: If neither or both of ``layers`` and ``layer_sizes`` are
            given, or if adjacent layers disagree on their width.
    """

    def __init__(
        self,
        layers: Sequence[nn.Module] | None = None,
        *,
        layer_sizes: Sequence[int] | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        if (layers is None) == (layer_sizes is None):
            raise ValueError("pass exactly one of layers and layer_sizes")
        if layers is None:
            sizes = tuple(int(size) for size in layer_sizes)
            if len(sizes) < 2 or any(size <= 0 for size in sizes):
                raise ValueError(f"layer_sizes needs at least two positive widths, got {sizes}")
            layers = [
                EPLinear(fan_in, fan_out, device=device, dtype=dtype)
                for fan_in, fan_out in zip(sizes[:-1], sizes[1:])
            ]
        self.layers = nn.ModuleList(layers)
        if len(self.layers) == 0:
            raise ValueError("the network needs at least one layer")
        for index in range(1, len(self.layers)):
            if self.layers[index].in_features != self.layers[index - 1].out_features:
                raise ValueError(
                    f"layer {index} expects {self.layers[index].in_features} inputs, "
                    f"but layer {index - 1} has {self.layers[index - 1].out_features} spins"
                )
        self.layer_sizes = (self.layers[0].in_features,) + tuple(
            layer.out_features for layer in self.layers
        )

    def _validate_input_batch(self, inputs: torch.Tensor) -> None:
        input_width = self.layer_sizes[0]
        if inputs.ndim != 2 or inputs.shape[1] != input_width:
            raise ValueError(
                f"inputs must have shape (B, {input_width}), got {tuple(inputs.shape)}"
            )

    @staticmethod
    def _phase_target(
        target: torch.Tensor | None, beta: float, expected_shape: tuple[int, ...]
    ) -> torch.Tensor | None:
        if not math.isfinite(beta):
            raise ValueError("beta must be finite")
        if beta > 0.0:
            if target is None:
                raise ValueError("the nudged phase requires a target")
            if target.shape != expected_shape:
                raise ValueError(
                    f"target must have shape {expected_shape}, got {tuple(target.shape)}"
                )
            return target
        return None

    def energy(self, inputs: torch.Tensor, states: Sequence[torch.Tensor]) -> torch.Tensor:
        """Return ``E`` for each row.

        Args:
            inputs: Clamped inputs of shape ``(B, n_in)``.
            states: One ``(B, n_l)`` tensor of ``+-1``
                spins per layer, output last.

        Returns:
            Energies of shape ``(B,)``.

        Raises:
            ValueError: If the input or layer states do not match the network shape.
        """
        self._validate_input_batch(inputs)
        if len(states) != len(self.layers):
            raise ValueError(f"expected {len(self.layers)} layer states, got {len(states)}")

        batch_size = inputs.shape[0]
        total = inputs.new_zeros(batch_size)
        previous = inputs
        for index, (layer, state) in enumerate(zip(self.layers, states), start=1):
            expected_shape = (batch_size, layer.out_features)
            if state.shape != expected_shape:
                raise ValueError(
                    f"state for layer {index} must have shape {expected_shape}, "
                    f"got {tuple(state.shape)}"
                )
            total = total - (state * (layer.drive(previous) + layer.bias_vector())).sum(-1)
            previous = state
        return total

    def forward(self, inputs: torch.Tensor, states: Sequence[torch.Tensor]) -> torch.Tensor:
        """Compute the free energy. Same as :meth:`energy`."""
        return self.energy(inputs, states)

    def ising_matrix(
        self, inputs: torch.Tensor, target: torch.Tensor | None = None, beta: float = 0.0
    ) -> np.ndarray:
        """Return the Ising matrix of one sample, auxiliary spin last.

        For spins ``s`` and ``z = [s, 1]``, ``-z^T J z`` equals
        ``E + beta * 1/2 ||s^L - y||^2`` up to a constant that does not depend
        on ``s``. Columns follow layer order, with each convolutional block
        flattened in channel, height, width order.

        Args:
            inputs: One clamped input of shape ``(n_in,)``.
            target: ``+-1`` output target of shape
                ``(n_out,)``. Required when ``beta > 0``.
            beta: Finite nudging coefficient.

        Returns:
            Symmetric ``float64`` matrix of shape ``(n + 1, n + 1)``,
            ``n`` the number of spins.

        Raises:
            ValueError: If beta is non-finite, the input shape is invalid, or a required
                target is missing or has the wrong shape.
        """
        beta = float(beta)
        input_shape = (self.layer_sizes[0],)
        if inputs.shape != input_shape:
            raise ValueError(f"inputs must have shape {input_shape}, got {tuple(inputs.shape)}")
        target = self._phase_target(target, beta, (self.layer_sizes[-1],))
        widths = self.layer_sizes[1:]
        starts = np.cumsum((0,) + widths).tolist()
        size = starts[-1]
        with torch.no_grad():
            matrix = torch.zeros((size + 1, size + 1), dtype=torch.float64)
            last = len(self.layers) - 1
            for index, layer in enumerate(self.layers):
                cols = slice(starts[index], starts[index + 1])
                field = layer.bias_vector().detach().to(torch.float64)
                if index == 0:
                    drive = layer.drive(inputs.unsqueeze(0).to(layer.weight.dtype))
                    field = field + drive.reshape(-1).to(torch.float64)
                else:
                    # Symmetry counts each coupling twice in the quadratic form.
                    block = 0.5 * layer.coupling().detach().to(torch.float64).cpu()
                    rows = slice(starts[index - 1], starts[index])
                    matrix[rows, cols] = block
                    matrix[cols, rows] = block.T
                if index == last and target is not None:
                    field = field + beta * target.detach().to(torch.float64)
                # The reference spin encodes the local field.
                half_field = 0.5 * field.cpu()
                matrix[cols, size] = half_field
                matrix[size, cols] = half_field
        return matrix.numpy()

    def equilibrate(
        self,
        inputs: torch.Tensor,
        sampler: Any,
        target: torch.Tensor | None = None,
        beta: float = 0.0,
    ) -> list[torch.Tensor]:
        """Relax each row with ``sampler`` and return the lowest-energy spins.

        Args:
            inputs: Clamped inputs of shape ``(B, n_in)``.
            sampler: Kaiwu optimizer whose ``solve(ising_mat)`` returns ``+-1``
                rows with the auxiliary spin last.
            target: ``+-1`` targets of shape
                ``(B, n_out)``. Required when ``beta > 0``.
            beta: Finite nudging coefficient.

        Returns:
            One ``(B, n_l)`` tensor of ``+-1`` spins per
            layer, output last.

        Raises:
            ValueError: If beta is non-finite, the input batch shape is invalid, or a
                required target is missing or has the wrong shape.
            RuntimeError: If ``sampler.solve`` does not return spin rows of the
                Ising matrix size.
        """
        self._validate_input_batch(inputs)
        beta = float(beta)
        batch_size = inputs.shape[0]
        target = self._phase_target(target, beta, (batch_size, self.layer_sizes[-1]))
        rows: list[np.ndarray] = []
        for index in range(batch_size):
            row_target = None if target is None else target[index]
            ising_mat = self.ising_matrix(inputs[index], row_target, beta)
            with kpp_caller_context():
                solution = sampler.solve(ising_mat)
            spins = np.atleast_2d(np.asarray(solution, dtype=np.float64))
            if spins.ndim != 2 or spins.shape[0] == 0 or spins.shape[1] != ising_mat.shape[0]:
                raise RuntimeError(
                    f"sampler must return spin rows of length {ising_mat.shape[0]}, "
                    f"got shape {spins.shape}"
                )
            # Kaiwu returns an unordered pool. Fix the reference spin before decoding.
            spins = spins * spins[:, -1:]
            hamiltonian = -np.einsum("bi,ij,bj->b", spins, ising_mat, spins)
            rows.append(spins[int(np.argmin(hamiltonian)), :-1])
        parameter = self.layers[0].weight
        states = torch.as_tensor(np.stack(rows), dtype=parameter.dtype, device=parameter.device)
        return list(torch.split(states, list(self.layer_sizes[1:]), dim=1))

    def objective(
        self,
        inputs: torch.Tensor,
        free_states: Sequence[torch.Tensor],
        nudged_states: Sequence[torch.Tensor],
        beta: float,
    ) -> torch.Tensor:
        """Return the EP loss ``mean((E_nudged - E_free) / beta)``.

        The solver states are constants. Differentiating the energies gives
        the free-minus-nudged correlation difference, so
        minimising it with any PyTorch optimizer applies the EP update.

        Args:
            inputs: Clamped inputs of shape ``(B, n_in)``.
            free_states: States from ``beta == 0``.
            nudged_states: States from ``beta``.
            beta: Finite, strictly positive nudging coefficient.

        Returns:
            Scalar loss.

        Raises:
            ValueError: If ``beta`` is non-finite or not strictly positive.
        """
        beta = float(beta)
        if not math.isfinite(beta) or beta <= 0.0:
            raise ValueError("objective requires a finite, strictly positive beta")
        free = [state.detach() for state in free_states]
        nudged = [state.detach() for state in nudged_states]
        return ((self.energy(inputs, nudged) - self.energy(inputs, free)) / beta).mean()
