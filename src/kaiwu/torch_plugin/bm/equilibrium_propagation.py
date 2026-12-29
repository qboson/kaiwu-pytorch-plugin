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

from ..usage_stats import kpp_caller_context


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
            torch.empty(
                self.in_features, self.out_features, dtype=dtype, device=device
            ).uniform_(-limit, limit)
        )
        self.bias = nn.Parameter(
            torch.zeros(self.out_features, dtype=dtype, device=device)
        )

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
        self.bias = nn.Parameter(
            torch.zeros(int(out_channels), dtype=dtype, device=device)
        )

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
        basis = torch.eye(
            self.in_features, dtype=self.weight.dtype, device=self.weight.device
        )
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
        output_penalty: Nonnegative weight for the squared one-hot output
            penalty ``output_penalty * (sum(s^L) + n_out - 2)^2``. Defaults to
            ``0.0`` (disabled).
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
        output_penalty: float = 0.0,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.output_penalty = float(output_penalty)
        if (layers is None) == (layer_sizes is None):
            raise ValueError("pass exactly one of layers and layer_sizes")
        if layers is None:
            sizes = tuple(int(size) for size in layer_sizes)
            if len(sizes) < 2 or any(size <= 0 for size in sizes):
                raise ValueError(
                    f"layer_sizes needs at least two positive widths, got {sizes}"
                )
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

    def energy(
        self, inputs: torch.Tensor, states: Sequence[torch.Tensor]
    ) -> torch.Tensor:
        """Return ``E`` for each row.

        The linear input field follows the solver projection precision.
        Round it back to FP32 only after adding its bias.

        Args:
            inputs: Clamped inputs of shape ``(B, n_in)``.
            states: One ``(B, n_l)`` tensor of ``+-1``
                spins per layer, output last.

        Returns:
            Energies of shape ``(B,)``.
        """
        return self._energy_terms(inputs, states, skip_input=False)

    def _energy_terms(self, inputs, states, *, skip_input):
        """Sum layer energies, optionally leaving the common projection to objective."""
        total = inputs.new_zeros(inputs.shape[0])
        previous = inputs
        for index, (layer, state) in enumerate(zip(self.layers, states)):
            if index == 0 and skip_input:
                previous = state
                continue
            if index == 0:
                field = self._input_drive(layer, previous, bias=layer.bias_vector())
            else:
                field = layer.drive(previous) + layer.bias_vector()
            total = total - (state * field).sum(-1)
            previous = state
        if self.output_penalty > 0.0:
            residual = states[-1].sum(dim=-1) + (self.layer_sizes[-1] - 2)
            total = total + self.output_penalty * residual.square()
        return total

    def forward(
        self, inputs: torch.Tensor, states: Sequence[torch.Tensor]
    ) -> torch.Tensor:
        """Compute the free energy. Same as :meth:`energy`."""
        return self.energy(inputs, states)

    def _apply_output_penalty(self, matrix: torch.Tensor) -> None:
        """Add the squared one-hot output penalty to an Ising matrix in place."""
        classes = self.layer_sizes[-1]
        size = matrix.shape[0] - 1
        out = slice(size - classes, size)
        matrix[out, out] -= self.output_penalty * (
            1.0 - torch.eye(classes, dtype=torch.float64)
        )
        bias_term = self.output_penalty * (classes - 2)
        matrix[out, size] -= bias_term
        matrix[size, out] -= bias_term

    @staticmethod
    def _input_drive(layer, inputs, *, bias=None):
        """Project the inputs, optionally folding in the first energy bias."""
        wide = (
            isinstance(layer, EPLinear)
            and type(layer).drive is EPLinear.drive
            and "drive" not in layer.__dict__
            and inputs.dtype == layer.weight.dtype == torch.float32
            and layer.weight.device.type in ("cpu", "cuda")
            and not torch.is_autocast_enabled(layer.weight.device.type)
        )
        # A single row and a batch can use different FP32 reduction orders.
        # Rounding before adding the bias can reverse the preferred spin.
        drive = inputs.double() @ layer.weight.double() if wide else layer.drive(inputs)
        if bias is None:
            return drive
        field = drive + bias
        return field.float() if wide and bias.dtype == torch.float32 else field

    def ising_matrix(
        self,
        inputs: torch.Tensor,
        target: torch.Tensor | None = None,
        beta: float = 0.0,
    ) -> np.ndarray:
        """Return the Ising matrix of one sample, auxiliary spin last.

        For spins ``s`` and ``z = [s, 1]``, ``-z^T J z`` equals
        ``E + beta * 1/2 ||s^L - y||^2`` up to a constant that does not depend
        on ``s``. Columns follow layer order, with each convolutional block
        flattened in channel, height, width order. Outside autocast, built-in
        FP32 linear input projections on CPU and CUDA use FP64 to retain
        residuals through cancellation with the first bias.

        Args:
            inputs: One clamped input of shape ``(n_in,)``.
            target: ``+-1`` output target of shape
                ``(n_out,)``. Required when ``beta > 0``.
            beta: Nudging coefficient.

        Returns:
            Symmetric ``float64`` matrix of shape ``(n + 1, n + 1)``,
            ``n`` the number of spins.

        Raises:
            ValueError: If ``beta > 0`` and ``target`` is missing.
        """
        beta = float(beta)
        if beta > 0.0 and target is None:
            raise ValueError("the nudged phase requires a target")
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
                    drive = self._input_drive(
                        layer, inputs.reshape(1, -1).to(layer.weight.dtype)
                    )
                    field = field + drive.reshape(-1).to(torch.float64)
                else:
                    # Symmetry counts each coupling twice in the quadratic form.
                    block = 0.5 * layer.coupling().detach().to(torch.float64).cpu()
                    rows = slice(starts[index - 1], starts[index])
                    matrix[rows, cols] = block
                    matrix[cols, rows] = block.T
                if index == last and beta > 0.0:
                    field = field + beta * target.detach().to(torch.float64).reshape(-1)
                # The reference spin encodes the local field.
                half_field = 0.5 * field.cpu()
                matrix[cols, size] = half_field
                matrix[size, cols] = half_field
            if self.output_penalty > 0.0:
                self._apply_output_penalty(matrix)
        return matrix.numpy()

    def _batch_ising_components(
        self, inputs: torch.Tensor, target: torch.Tensor | None, beta: float
    ) -> tuple[np.ndarray, torch.Tensor, np.ndarray]:
        """Build the shared coupling matrix once and compute all batch fields on device."""
        beta = float(beta)
        if beta > 0.0 and target is None:
            raise ValueError("the nudged phase requires a target")
        widths = self.layer_sizes[1:]
        starts = np.cumsum((0,) + widths).tolist()
        size = starts[-1]
        parameter = self.layers[0].weight
        device, dtype = parameter.device, parameter.dtype
        with torch.no_grad():
            template = np.zeros((size + 1, size + 1), dtype=np.float64)
            for index in range(1, len(self.layers)):
                block = (
                    0.5
                    * self.layers[index]
                    .coupling()
                    .detach()
                    .to(torch.float64)
                    .cpu()
                    .numpy()
                )
                rows = slice(starts[index - 1], starts[index])
                cols = slice(starts[index], starts[index + 1])
                template[rows, cols] = block
                template[cols, rows] = block.T
            if self.output_penalty > 0.0:
                classes = self.layer_sizes[-1]
                out = slice(size - classes, size)
                template[out, out] -= self.output_penalty * (
                    1.0 - np.eye(classes, dtype=np.float64)
                )

            base_bias = torch.cat(
                [layer.bias_vector().detach() for layer in self.layers]
            ).to(device=device, dtype=dtype)
            fields = (0.5 * base_bias).unsqueeze(0).expand(inputs.shape[0], -1).clone()
            first = self.layers[0]
            drives = self._input_drive(first, inputs.to(device=device, dtype=dtype)).detach()
            fields[:, : first.out_features].add_(drives, alpha=0.5)
            if self.output_penalty > 0.0:
                classes = self.layer_sizes[-1]
                fields[:, -classes:].sub_(self.output_penalty * (classes - 2))
            if beta > 0.0:
                classes = self.layer_sizes[-1]
                target_tensor = (
                    target.detach()
                    .to(device=device, dtype=dtype)
                    .reshape(inputs.shape[0], -1)
                )
                fields[:, -classes:].add_(target_tensor, alpha=0.5 * beta)
            fields_cpu = fields.to(torch.float64).cpu().numpy()
        return template, fields, fields_cpu

    def _select_best_candidates(
        self,
        raw: np.ndarray | Sequence[np.ndarray],
        fields: torch.Tensor,
        counts: list[int] | None = None,
    ) -> torch.Tensor:
        """Decode the auxiliary gauge and rank batch candidate pools on device."""
        with torch.no_grad():
            if counts is None:
                raw_tensor = torch.as_tensor(
                    raw, dtype=torch.int8, device=fields.device
                )
                candidates = (raw_tensor[..., :-1] * raw_tensor[..., -1:]).to(
                    fields.dtype
                )
                batch, k, width = candidates.shape
                if k == 1:
                    return candidates.squeeze(1)
                scores = (2.0 * (candidates * fields.unsqueeze(1)).sum(dim=-1)).reshape(
                    -1
                )
                flat = candidates.reshape(batch * k, width)
            else:
                all_raw = np.concatenate(raw, axis=0)
                raw_tensor = torch.as_tensor(
                    all_raw, dtype=torch.int8, device=fields.device
                )
                flat = (raw_tensor[:, :-1] * raw_tensor[:, -1:]).to(fields.dtype)
                row_idx = torch.as_tensor(
                    np.repeat(np.arange(len(counts)), counts), device=fields.device
                )
                scores = 2.0 * (flat * fields.index_select(0, row_idx)).sum(dim=1)
            layer_states = torch.split(flat, list(self.layer_sizes[1:]), dim=1)
            for index in range(1, len(self.layers)):
                scores.add_(
                    (
                        self.layers[index].drive(layer_states[index - 1])
                        * layer_states[index]
                    ).sum(dim=1)
                )
            if self.output_penalty > 0.0:
                scores.sub_(self.output_penalty * layer_states[-1].sum(dim=1).square())
            if counts is None:
                best = scores.view(batch, k).argmax(dim=1)
                return candidates[torch.arange(batch, device=fields.device), best]
            starts = np.cumsum([0] + counts[:-1])
            scores_cpu = scores.cpu().numpy()
            best_idx = [
                int(start + np.argmax(scores_cpu[start : start + count]))
                for start, count in zip(starts, counts)
            ]
            return flat.index_select(0, torch.as_tensor(best_idx, device=fields.device))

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
            beta: Nudging coefficient.

        Returns:
            One ``(B, n_l)`` tensor of ``+-1`` spins per
            layer, output last.

        Raises:
            ValueError: If ``beta > 0`` and ``target`` is missing.
            RuntimeError: If ``sampler.solve`` does not return spin rows of the
                Ising matrix size.
        """
        batch_size = inputs.shape[0]
        shared = (
            type(self).ising_matrix is EquilibriumPropagation.ising_matrix
            and batch_size > 0
        )
        if shared:
            template, fields, fields_cpu = self._batch_ising_components(
                inputs, target, beta
            )
            width = template.shape[0]
            ising_mat = template.copy()
            buffer: np.ndarray | None = None
            pools: list[np.ndarray] | None = None
            for index in range(batch_size):
                ising_mat[:-1, -1] = fields_cpu[index]
                ising_mat[-1, :-1] = fields_cpu[index]
                with kpp_caller_context():
                    solution = sampler.solve(ising_mat)
                spins = np.atleast_2d(np.asarray(solution, dtype=np.int8))
                if spins.ndim != 2 or spins.shape[0] == 0 or spins.shape[1] != width:
                    raise RuntimeError(
                        f"sampler must return spin rows of length {width}, "
                        f"got shape {spins.shape}"
                    )
                if pools is not None:
                    pools.append(spins)
                elif buffer is None:
                    buffer = np.empty(
                        (batch_size, spins.shape[0], width), dtype=np.int8
                    )
                    buffer[0] = spins
                elif spins.shape[0] == buffer.shape[1]:
                    buffer[index] = spins
                else:
                    pools = [buffer[j] for j in range(index)]
                    pools.append(spins)
            if pools is None:
                states = self._select_best_candidates(buffer, fields)
            else:
                states = self._select_best_candidates(
                    pools, fields, [len(p) for p in pools]
                )
            return list(torch.split(states, list(self.layer_sizes[1:]), dim=1))

        rows: list[np.ndarray] = []
        for index in range(batch_size):
            row_target = None if target is None else target[index]
            ising_mat = self.ising_matrix(inputs[index], row_target, beta)
            with kpp_caller_context():
                solution = sampler.solve(ising_mat)
            spins = np.atleast_2d(np.asarray(solution, dtype=np.float64))
            if (
                spins.ndim != 2
                or spins.shape[0] == 0
                or spins.shape[1] != ising_mat.shape[0]
            ):
                raise RuntimeError(
                    f"sampler must return spin rows of length {ising_mat.shape[0]}, "
                    f"got shape {spins.shape}"
                )
            # Kaiwu returns an unordered pool. Fix the reference spin before decoding.
            spins = spins * spins[:, -1:]
            hamiltonian = -np.einsum("bi,ij,bj->b", spins, ising_mat, spins)
            rows.append(spins[int(np.argmin(hamiltonian)), :-1])
        parameter = self.layers[0].weight
        states = torch.as_tensor(
            np.stack(rows), dtype=parameter.dtype, device=parameter.device
        )
        return list(torch.split(states, list(self.layer_sizes[1:]), dim=1))

    def _input_phase_gap(self, inputs, free, nudged):
        """Cancel unchanged first-layer spins before summing over sites."""
        if (
            type(self).energy is not EquilibriumPropagation.energy
            or "energy" in self.__dict__
            or self.layers[0].__class__ is not EPLinear
            or len(free) != len(self.layers)
            or len(nudged) != len(free)
        ):
            return None
        if (
            inputs.dtype != torch.float32
            or inputs.device.type not in ("cpu", "cuda")
            or torch.is_autocast_enabled(inputs.device.type)
        ):
            return None
        for layer, left, right in zip(self.layers, free, nudged):
            if (
                type(layer) not in (EPLinear, EPConv2d)
                or "drive" in layer.__dict__
                or "bias_vector" in layer.__dict__
                or any(t.dtype != torch.float32 for t in (layer.bias, layer.weight, left, right))
            ):
                return None

        first = self.layers[0]
        field = self._input_drive(first, inputs) + first.bias
        return ((free[0] - nudged[0]) * field).sum(-1)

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

        For built-in FP32 networks starting with a linear layer on CPU
        or CUDA outside autocast, subtract first-layer spins before the
        energy reduction. This can preserve a gap smaller than the
        spacing between two FP32 row energies.

        Args:
            inputs: Clamped inputs of shape ``(B, n_in)``.
            free_states: States from ``beta == 0``.
            nudged_states: States from ``beta``.
            beta: Strictly positive nudging coefficient.

        Returns:
            Scalar loss.

        Raises:
            ValueError: If ``beta`` is not strictly positive.
        """
        if float(beta) <= 0.0:
            raise ValueError("objective requires a strictly positive beta")
        free = [state.detach() for state in free_states]
        nudged = [state.detach() for state in nudged_states]
        gap = self._input_phase_gap(inputs, free, nudged)
        if gap is not None:
            if len(self.layers) > 1 or self.output_penalty > 0.0:
                rest = self._energy_terms(inputs, nudged, skip_input=True)
                rest = rest - self._energy_terms(inputs, free, skip_input=True)
                gap = gap + rest
            return (gap / float(beta)).mean().float()
        return (
            (self.energy(inputs, nudged) - self.energy(inputs, free)) / float(beta)
        ).mean()
