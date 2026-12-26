# -*- coding: utf-8 -*-
# Copyright (C) 2022-2026 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Potts (Categorical-Bernoulli) Restricted Boltzmann Machine."""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .abstract_boltzmann_machine import AbstractBoltzmannMachine

__all__ = ["PottsRestrictedBoltzmannMachine"]


def _validate_positive_int(value: int, name: str) -> int:
    """Validate that ``value`` is a positive integer (excluding booleans)."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


class PottsRestrictedBoltzmannMachine(AbstractBoltzmannMachine):
    """Restricted Boltzmann Machine with categorical (Potts) visible units.

    Each of the ``num_visible`` visible variables takes one of
    ``num_categories`` discrete states represented by a one-hot vector of
    length ``num_categories``, while the ``num_hidden`` hidden units are
    binary Bernoulli variables in ``{0, 1}``.

    The joint energy of a flattened state ``[v, h]`` of length
    ``num_visible * num_categories + num_hidden`` is:

    ``E(v, h) = -sum_{i,k} a_{i,k} v_{i,k} - sum_j b_j h_j - sum_{i,k,j} v_{i,k} W_{i,k,j} h_j``

    For Kaiwu Ising compilation, each visible group receives a quadratic
    one-hot penalty ``onehot_penalty * (sum_k v_{i,k} - 1)^2`` so that
    ground states of the compiled Ising matrix correspond to valid one-hot
    configurations with zero diagonal entries.

    Args:
        num_visible: Number of categorical visible variables.
        num_categories: Number of discrete categories per visible variable
            (must be at least ``2``).
        num_hidden: Number of binary hidden units.
        onehot_penalty: Non-negative quadratic penalty enforcing one-hot
            encodings in the compiled Ising matrix. Defaults to ``2.0``.
        quadratic_coef: Optional coupling tensor of shape
            ``(num_visible, num_categories, num_hidden)``.
        visible_bias: Optional visible bias tensor of shape
            ``(num_visible, num_categories)``.
        hidden_bias: Optional hidden bias tensor of shape ``(num_hidden,)``.
        dtype: Parameter floating-point dtype. Defaults to ``torch.float32``.
        device: Optional parameter device.
    """

    def __init__(
        self,
        num_visible: int,
        num_categories: int,
        num_hidden: int,
        onehot_penalty: float = 2.0,
        quadratic_coef: torch.Tensor | None = None,
        visible_bias: torch.Tensor | None = None,
        hidden_bias: torch.Tensor | None = None,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__(device=device)
        self.num_visible = _validate_positive_int(num_visible, "num_visible")
        if (
            isinstance(num_categories, bool)
            or not isinstance(num_categories, int)
            or num_categories < 2
        ):
            raise ValueError(
                f"num_categories must be an integer >= 2, got {num_categories!r}"
            )
        self.num_categories = num_categories
        self.num_hidden = _validate_positive_int(num_hidden, "num_hidden")

        self.onehot_penalty = float(onehot_penalty)
        if not math.isfinite(self.onehot_penalty) or self.onehot_penalty < 0.0:
            raise ValueError("onehot_penalty must be a finite non-negative number")

        self.dtype = dtype
        self.num_visible_bits = self.num_visible * self.num_categories
        self.num_nodes = self.num_visible_bits + self.num_hidden

        w_shape = (self.num_visible, self.num_categories, self.num_hidden)
        if quadratic_coef is not None:
            if tuple(quadratic_coef.shape) != w_shape:
                raise ValueError(
                    f"quadratic_coef must have shape {w_shape}, "
                    f"got {tuple(quadratic_coef.shape)}"
                )
            w_tensor = quadratic_coef.to(device=self.device, dtype=self.dtype)
        else:
            w_tensor = (
                torch.randn(w_shape, device=self.device, dtype=self.dtype) * 0.01
            )
        self.quadratic_coef = nn.Parameter(w_tensor)

        vb_shape = (self.num_visible, self.num_categories)
        if visible_bias is not None:
            if tuple(visible_bias.shape) != vb_shape:
                raise ValueError(
                    f"visible_bias must have shape {vb_shape}, "
                    f"got {tuple(visible_bias.shape)}"
                )
            vb_tensor = visible_bias.to(device=self.device, dtype=self.dtype)
        else:
            vb_tensor = torch.zeros(vb_shape, device=self.device, dtype=self.dtype)
        self.visible_bias = nn.Parameter(vb_tensor)

        hb_shape = (self.num_hidden,)
        if hidden_bias is not None:
            if tuple(hidden_bias.shape) != hb_shape:
                raise ValueError(
                    f"hidden_bias must have shape {hb_shape}, "
                    f"got {tuple(hidden_bias.shape)}"
                )
            hb_tensor = hidden_bias.to(device=self.device, dtype=self.dtype)
        else:
            hb_tensor = torch.zeros(hb_shape, device=self.device, dtype=self.dtype)
        self.hidden_bias = nn.Parameter(hb_tensor)

    def _apply(self, fn, recurse: bool = True) -> PottsRestrictedBoltzmannMachine:
        """Keep ``self.device`` and ``self.dtype`` synchronized on module moves."""
        module = super()._apply(fn, recurse)
        parameter = next(self.parameters(), None)
        if parameter is not None:
            self.device = parameter.device
            self.dtype = parameter.dtype
        return module

    def encode_visible(self, indices: torch.Tensor) -> torch.Tensor:
        """Encode 2-D integer category indices ``(B, num_visible)`` to flat one-hot.

        Args:
            indices: Integer tensor of shape ``(B, num_visible)`` with entries
                in ``[0, num_categories - 1]``.

        Returns:
            torch.Tensor: Flattened one-hot tensor of shape
            ``(B, num_visible * num_categories)``.
        """
        if indices.ndim != 2 or indices.shape[1] != self.num_visible:
            raise ValueError(
                f"indices must be a 2-D tensor of shape (B, {self.num_visible}), "
                f"got {tuple(indices.shape)}"
            )
        idx = indices.to(device=self.device, dtype=torch.long)
        if idx.numel() > 0 and (
            int(idx.min()) < 0 or int(idx.max()) >= self.num_categories
        ):
            raise ValueError(
                f"category indices out of range [0, {self.num_categories - 1}]"
            )
        onehot = F.one_hot(idx, num_classes=self.num_categories).to(dtype=self.dtype)
        return onehot.reshape(idx.shape[0], self.num_visible_bits)

    def _as_flat_visible(self, s_visible: torch.Tensor) -> torch.Tensor:
        """Normalize category indices, 3-D one-hot, or flat 2-D visible states."""
        if not s_visible.is_floating_point():
            return self.encode_visible(s_visible)
        tensor = s_visible.to(device=self.device, dtype=self.dtype)
        if (
            tensor.ndim == 3
            and tensor.shape[1] == self.num_visible
            and tensor.shape[2] == self.num_categories
        ):
            return tensor.reshape(tensor.shape[0], self.num_visible_bits)
        if tensor.ndim == 2 and tensor.shape[1] == self.num_visible_bits:
            return tensor
        raise ValueError(
            "s_visible must have shape (B, num_visible) for indices, "
            f"(B, {self.num_visible}, {self.num_categories}) for 3-D one-hot, "
            f"or (B, {self.num_visible_bits}) for flattened one-hot; "
            f"got {tuple(s_visible.shape)}"
        )

    def decode_visible(self, s_visible: torch.Tensor) -> torch.Tensor:
        """Decode flat or 3-D visible states into category indices ``(B, num_visible)``.

        Args:
            s_visible: Visible states of shape ``(B, num_visible_bits)`` or
                ``(B, num_visible, num_categories)``.

        Returns:
            torch.Tensor: Long tensor of argmax category indices ``(B, num_visible)``.
        """
        flat = self._as_flat_visible(s_visible)
        grouped = flat.view(flat.shape[0], self.num_visible, self.num_categories)
        return grouped.argmax(dim=-1)

    def onehot_satisfaction_rate(self, s_all: torch.Tensor) -> float:
        """Return the fraction of rows whose visible groups are all valid one-hot.

        Args:
            s_all: Full state tensor of shape ``(B, num_nodes)`` or visible
                tensor of shape ``(B, num_visible_bits)``.

        Returns:
            float: Fraction of samples in ``[0.0, 1.0]`` with exact group sums
            of ``1`` and binary ``0/1`` visible entries.
        """
        visible = s_all[:, : self.num_visible_bits]
        grouped = visible.reshape(visible.shape[0], self.num_visible, self.num_categories)
        is_binary = (grouped == 0) | (grouped == 1)
        group_sums_one = grouped.sum(dim=-1) == 1
        valid_rows = is_binary.all(dim=(1, 2)) & group_sums_one.all(dim=1)
        return float(valid_rows.float().mean().item())

    def forward(self, s_all: torch.Tensor) -> torch.Tensor:
        """Compute the Potts RBM Hamiltonian for flattened states ``(B, num_nodes)``.

        Args:
            s_all: Joint state tensor of shape ``(B, num_visible * num_categories + num_hidden)``.

        Returns:
            torch.Tensor: Energies of shape ``(B,)``.
        """
        states = s_all.to(device=self.device, dtype=self.dtype)
        s_visible = states[:, : self.num_visible_bits]
        s_hidden = states[:, self.num_visible_bits :]
        weight_2d = self.quadratic_coef.reshape(self.num_visible_bits, self.num_hidden)
        vis_bias_1d = self.visible_bias.reshape(self.num_visible_bits)
        interaction = torch.sum((s_visible @ weight_2d) * s_hidden, dim=-1)
        return -(s_visible @ vis_bias_1d) - (s_hidden @ self.hidden_bias) - interaction

    def free_energy(self, s_visible: torch.Tensor) -> torch.Tensor:
        """Compute the analytical visible free energy by summing out hidden units.

        Args:
            s_visible: Visible category indices, 3-D one-hot, or flattened 2-D
                one-hot states.

        Returns:
            torch.Tensor: Free energies of shape ``(B,)``.
        """
        flat_v = self._as_flat_visible(s_visible)
        weight_2d = self.quadratic_coef.reshape(self.num_visible_bits, self.num_hidden)
        vis_bias_1d = self.visible_bias.reshape(self.num_visible_bits)
        hidden_logits = flat_v @ weight_2d + self.hidden_bias
        return -(flat_v @ vis_bias_1d) - F.softplus(hidden_logits).sum(dim=-1)

    def get_hidden(
        self,
        s_visible: torch.Tensor,
        requires_grad: bool = False,
        bernoulli: bool = False,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Infer hidden activations or samples conditioned on visible states.

        Args:
            s_visible: Visible category indices, 3-D one-hot, or flattened 2-D
                one-hot states.
            requires_grad: Whether to enable gradient tracking through the
                conditional probabilities.
            bernoulli: If ``True``, draw binary Bernoulli hidden samples;
                otherwise return conditional probabilities.
            generator: Optional :class:`torch.Generator` for Bernoulli draws.

        Returns:
            torch.Tensor: Full state tensor of shape ``(B, num_nodes)``.
        """
        context = torch.enable_grad if requires_grad else torch.no_grad
        with context():
            flat_v = self._as_flat_visible(s_visible)
            weight_2d = self.quadratic_coef.reshape(
                self.num_visible_bits, self.num_hidden
            )
            prob = torch.sigmoid(flat_v @ weight_2d + self.hidden_bias)
            if bernoulli:
                rand = torch.rand(
                    prob.shape,
                    generator=generator,
                    device=prob.device,
                    dtype=prob.dtype,
                )
                hidden = (prob > rand).to(dtype=self.dtype)
            else:
                hidden = prob
            return torch.cat([flat_v, hidden], dim=-1)

    def get_visible(
        self,
        s_hidden: torch.Tensor,
        categorical: bool = False,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Infer visible softmax probabilities or categorical samples from hidden units.

        Args:
            s_hidden: Hidden states of shape ``(B, num_hidden)``.
            categorical: If ``True``, sample one-hot categorical visible states;
                otherwise return per-category softmax probabilities.
            generator: Optional :class:`torch.Generator` for categorical draws.

        Returns:
            torch.Tensor: Full state tensor of shape ``(B, num_nodes)``.
        """
        with torch.no_grad():
            hidden = s_hidden.to(device=self.device, dtype=self.dtype)
            weight_2d = self.quadratic_coef.reshape(
                self.num_visible_bits, self.num_hidden
            )
            logits = (hidden @ weight_2d.t()).view(
                hidden.shape[0], self.num_visible, self.num_categories
            ) + self.visible_bias
            probs = torch.softmax(logits, dim=-1)
            if categorical:
                flat_probs = probs.reshape(-1, self.num_categories)
                sampled_idx = torch.multinomial(
                    flat_probs, num_samples=1, generator=generator
                ).squeeze(-1)
                visible = F.one_hot(
                    sampled_idx, num_classes=self.num_categories
                ).to(dtype=self.dtype)
                visible = visible.view(hidden.shape[0], self.num_visible_bits)
            else:
                visible = probs.reshape(hidden.shape[0], self.num_visible_bits)
            return torch.cat([visible, hidden], dim=-1)

    def gibbs_sample(
        self,
        num_steps: int = 1,
        s_visible: torch.Tensor | None = None,
        num_samples: int | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Run block Gibbs sampling alternating hidden Bernoulli and visible softmax updates.

        Args:
            num_steps: Number of full visible -> hidden -> visible Gibbs steps.
            s_visible: Optional initial visible states (indices or one-hot).
            num_samples: Number of random chains when ``s_visible`` is omitted.
            generator: Optional :class:`torch.Generator` for reproducible chains.

        Returns:
            torch.Tensor: Sampled full states of shape ``(B, num_nodes)``.
        """
        num_steps = _validate_positive_int(num_steps, "num_steps")
        if s_visible is None and num_samples is None:
            raise ValueError("Either s_visible or num_samples must be provided")

        with torch.no_grad():
            if s_visible is not None:
                visible = self._as_flat_visible(s_visible)
            else:
                count = _validate_positive_int(num_samples, "num_samples")
                rand_idx = torch.randint(
                    0,
                    self.num_categories,
                    (count, self.num_visible),
                    generator=generator,
                    device=self.device,
                )
                visible = self.encode_visible(rand_idx)

            s_all = visible
            for _ in range(num_steps):
                s_all = self.get_hidden(
                    visible, bernoulli=True, generator=generator
                )
                hidden = s_all[:, self.num_visible_bits :]
                s_all = self.get_visible(
                    hidden, categorical=True, generator=generator
                )
                visible = s_all[:, : self.num_visible_bits]
            return s_all

    def _to_ising_matrix(self) -> np.ndarray:
        """Compile the penalized Potts RBM to a symmetric zero-diagonal Ising matrix.

        Returns:
            numpy.ndarray: Symmetric matrix of shape ``(num_nodes + 1, num_nodes + 1)``
            with an auxiliary gauge spin in the last row/column and zeros on the
            main diagonal.
        """
        with torch.no_grad():
            n_vis_bits = self.num_visible_bits
            n_total = self.num_nodes
            weight_2d = self.quadratic_coef.reshape(n_vis_bits, self.num_hidden)
            vis_bias_1d = self.visible_bias.reshape(n_vis_bits)

            # Effective binary objective: -L^T x - 0.5 * x^T Q x + const
            # with Q symmetric and strictly zero-diagonal.
            q_mat = torch.zeros(
                (n_total, n_total), device=self.device, dtype=self.dtype
            )
            if self.onehot_penalty > 0.0:
                cat = self.num_categories
                block = (
                    -2.0
                    * self.onehot_penalty
                    * (1.0 - torch.eye(cat, device=self.device, dtype=self.dtype))
                )
                for group in range(self.num_visible):
                    start = group * cat
                    q_mat[start : start + cat, start : start + cat] = block

            q_mat[:n_vis_bits, n_vis_bits:] = weight_2d
            q_mat[n_vis_bits:, :n_vis_bits] = weight_2d.t()

            linear = torch.cat(
                [vis_bias_1d + self.onehot_penalty, self.hidden_bias], dim=0
            )
            col_sums = q_mat.sum(dim=0)

            ising_mat = torch.zeros(
                (n_total + 1, n_total + 1), device=self.device, dtype=self.dtype
            )
            ising_mat[:-1, :-1] = q_mat / 8.0
            ising_bias = linear / 4.0 + col_sums / 8.0
            ising_mat[:-1, -1] = ising_bias
            ising_mat[-1, :-1] = ising_bias
            return ising_mat.cpu().numpy()

    def _project_visible_onehot(self, s_all: torch.Tensor) -> torch.Tensor:
        """Repair any visible group violating one-hot using conditional local fields."""
        repaired = s_all.clone()
        visible = repaired[:, : self.num_visible_bits].view(
            repaired.shape[0], self.num_visible, self.num_categories
        )
        hidden = repaired[:, self.num_visible_bits :]
        is_binary = (visible == 0) | (visible == 1)
        valid_groups = is_binary.all(dim=-1) & (visible.sum(dim=-1) == 1)
        if bool(valid_groups.all()):
            return repaired

        weight_2d = self.quadratic_coef.reshape(self.num_visible_bits, self.num_hidden)
        fields = (hidden @ weight_2d.t()).view(
            repaired.shape[0], self.num_visible, self.num_categories
        ) + self.visible_bias
        best_idx = fields.argmax(dim=-1)
        projected = F.one_hot(best_idx, num_classes=self.num_categories).to(
            dtype=repaired.dtype
        )
        repaired_vis = torch.where(valid_groups.unsqueeze(-1), visible, projected)
        repaired[:, : self.num_visible_bits] = repaired_vis.reshape(
            repaired.shape[0], self.num_visible_bits
        )
        return repaired

    def sample(self, sampler, *, enforce_onehot: bool = False) -> torch.Tensor:
        """Sample states from the Potts RBM using a Kaiwu Ising optimizer.

        Args:
            sampler: Kaiwu SDK optimizer implementing ``solve(ising_mat)``.
            enforce_onehot: If ``True``, repair any visible group violating
                the one-hot constraint by selecting the minimum-energy category
                given the sampled hidden units.

        Returns:
            torch.Tensor: Sampled full states of shape ``(B, num_nodes)`` on
            ``self.device`` with ``self.dtype``.
        """
        samples = super().sample(sampler).to(device=self.device, dtype=self.dtype)
        if enforce_onehot:
            with torch.no_grad():
                samples = self._project_visible_onehot(samples)
        return samples
