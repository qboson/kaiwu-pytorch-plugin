# -*- coding: utf-8 -*-
# Copyright (C) 2022-2025 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Conditional Restricted Boltzmann Machine (CRBM) for temporal sequence modeling.

Implements Taylor, Hinton & Roweis (NeurIPS 2006) Conditional RBM, where
visible and hidden biases at step ``t`` are dynamically conditioned on the
previous ``history_steps`` visible frames via directed autoregressive weights.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConditionalRBM(nn.Module):
    """Conditional RBM for binary time-series modeling and sequence rollout.

    Dynamic biases conditioned on flattened history ``h_hist = [v_{t-n}, ..., v_{t-1}]``::

        b_v_dyn = b_v + h_hist @ A
        b_h_dyn = b_h + h_hist @ B
        E(v_t, h_t | h_hist) = -v_t^T b_v_dyn - h_t^T b_h_dyn - v_t^T W h_t

    Args:
        num_visible: Dimension of each visible frame.
        num_hidden: Number of binary hidden units.
        history_steps: Number of past visible frames ``n`` to condition on (>= 1).
        device: Optional target ``torch.device``.
    """

    def __init__(
        self,
        num_visible: int,
        num_hidden: int,
        history_steps: int = 2,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        if num_visible <= 0:
            raise ValueError("num_visible must be a positive integer.")
        if num_hidden <= 0:
            raise ValueError("num_hidden must be a positive integer.")
        if history_steps <= 0:
            raise ValueError("history_steps must be a positive integer.")

        self.num_visible = int(num_visible)
        self.num_hidden = int(num_hidden)
        self.history_steps = int(history_steps)
        self.history_dim = self.num_visible * self.history_steps
        self.device = (
            device
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.visible_weights = nn.Parameter(
            torch.randn(self.num_visible, self.num_hidden, device=self.device) * 0.01
        )
        self.history_to_visible = nn.Parameter(
            torch.randn(self.history_dim, self.num_visible, device=self.device) * 0.01
        )
        self.history_to_hidden = nn.Parameter(
            torch.randn(self.history_dim, self.num_hidden, device=self.device) * 0.01
        )
        self.visible_bias = nn.Parameter(
            torch.zeros(self.num_visible, device=self.device)
        )
        self.hidden_bias = nn.Parameter(
            torch.zeros(self.num_hidden, device=self.device)
        )

    def _apply(self, fn, recurse: bool = True):
        module = super()._apply(fn, recurse)
        param = next(self.parameters(), None)
        if param is not None:
            self.device = param.device
        return module

    def _flatten_history(self, history: torch.Tensor) -> torch.Tensor:
        """Accept history of shape ``(B, n, V)`` or ``(B, n * V)`` and return ``(B, n * V)``."""
        hist = history.to(device=self.device, dtype=self.visible_weights.dtype)
        if hist.ndim == 3:
            if hist.shape[1] != self.history_steps or hist.shape[2] != self.num_visible:
                raise ValueError(
                    f"Expected 3-D history shape (B, {self.history_steps}, "
                    f"{self.num_visible}), got {tuple(hist.shape)}."
                )
            return hist.reshape(hist.shape[0], self.history_dim)
        if hist.ndim == 2:
            if hist.shape[1] != self.history_dim:
                raise ValueError(
                    f"Expected 2-D history shape (B, {self.history_dim}), "
                    f"got {tuple(hist.shape)}."
                )
            return hist
        raise ValueError(f"history must be 2-D or 3-D, got {hist.ndim}-D.")

    def dynamic_biases(
        self,
        history: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute history-conditioned visible and hidden biases ``(b_v_dyn, b_h_dyn)``."""
        hist_flat = self._flatten_history(history)
        dyn_bv = self.visible_bias.unsqueeze(0) + hist_flat @ self.history_to_visible
        dyn_bh = self.hidden_bias.unsqueeze(0) + hist_flat @ self.history_to_hidden
        return dyn_bv, dyn_bh

    def energy(
        self,
        visible: torch.Tensor,
        hidden: torch.Tensor,
        history: torch.Tensor,
    ) -> torch.Tensor:
        """Compute conditional joint energy ``E(v_t, h_t | history)``."""
        v = visible.to(device=self.device, dtype=self.visible_weights.dtype)
        h = hidden.to(device=self.device, dtype=self.visible_weights.dtype)
        dyn_bv, dyn_bh = self.dynamic_biases(history)

        vis_term = torch.sum(v * dyn_bv, dim=-1)
        hid_term = torch.sum(h * dyn_bh, dim=-1)
        vh_term = torch.sum((v @ self.visible_weights) * h, dim=-1)
        return -(vis_term + hid_term + vh_term)

    def free_energy(
        self,
        visible: torch.Tensor,
        history: torch.Tensor,
    ) -> torch.Tensor:
        """Compute exact conditional free energy ``F(v_t | history)``."""
        v = visible.to(device=self.device, dtype=self.visible_weights.dtype)
        dyn_bv, dyn_bh = self.dynamic_biases(history)

        vis_term = torch.sum(v * dyn_bv, dim=-1)
        hid_term = F.softplus(v @ self.visible_weights + dyn_bh).sum(dim=-1)
        return -(vis_term + hid_term)

    def _conditional_gibbs_step(
        self,
        v_cur: torch.Tensor,
        dyn_bv: torch.Tensor,
        dyn_bh: torch.Tensor,
        generator: Optional[torch.Generator] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one conditional block-Gibbs step with history biases clamped."""
        h_prob = torch.sigmoid(v_cur @ self.visible_weights + dyn_bh)
        h_draw = torch.rand(
            h_prob.shape,
            generator=generator,
            device=self.device,
            dtype=h_prob.dtype,
        )
        h_sample = (h_draw < h_prob).to(dtype=h_prob.dtype)

        v_prob = torch.sigmoid(h_sample @ self.visible_weights.t() + dyn_bv)
        v_draw = torch.rand(
            v_prob.shape,
            generator=generator,
            device=self.device,
            dtype=v_prob.dtype,
        )
        v_next = (v_draw < v_prob).to(dtype=v_prob.dtype)
        return v_next, v_prob

    def cd_loss(
        self,
        visible: torch.Tensor,
        history: torch.Tensor,
        k_steps: int = 1,
        seed: Optional[int] = None,
    ) -> torch.Tensor:
        """Compute Rao-Blackwellized conditional Contrastive Divergence (CD-k) loss."""
        if k_steps <= 0:
            raise ValueError("k_steps must be a positive integer.")

        v_pos = visible.to(device=self.device, dtype=self.visible_weights.dtype)
        hist_flat = self._flatten_history(history)

        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device)
            generator.manual_seed(seed)

        with torch.no_grad():
            dyn_bv, dyn_bh = self.dynamic_biases(hist_flat)
            v_neg = v_pos.clone()
            for _ in range(k_steps):
                v_neg, _ = self._conditional_gibbs_step(
                    v_neg, dyn_bv, dyn_bh, generator=generator
                )

        return (
            self.free_energy(v_pos, hist_flat).mean()
            - self.free_energy(v_neg.detach(), hist_flat).mean()
        )

    def predict_next(
        self,
        history: torch.Tensor,
        num_gibbs_steps: int = 10,
        return_probs: bool = True,
        seed: Optional[int] = None,
    ) -> torch.Tensor:
        """Predict the next visible frame ``v_t`` conditioned on ``history``."""
        if num_gibbs_steps <= 0:
            raise ValueError("num_gibbs_steps must be a positive integer.")

        hist_flat = self._flatten_history(history)
        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device)
            generator.manual_seed(seed)

        with torch.no_grad():
            dyn_bv, dyn_bh = self.dynamic_biases(hist_flat)
            v_prob = torch.sigmoid(dyn_bv)
            v_draw = torch.rand(
                v_prob.shape,
                generator=generator,
                device=self.device,
                dtype=v_prob.dtype,
            )
            v_cur = (v_draw < v_prob).to(dtype=v_prob.dtype)

            for _ in range(num_gibbs_steps):
                v_cur, v_prob = self._conditional_gibbs_step(
                    v_cur, dyn_bv, dyn_bh, generator=generator
                )

            return v_prob if return_probs else v_cur

    def rollout(
        self,
        seed_history: torch.Tensor,
        num_future_steps: int,
        num_gibbs_steps: int = 10,
        threshold: float = 0.5,
        seed: Optional[int] = None,
    ) -> torch.Tensor:
        """Autoregressively generate ``num_future_steps`` frames from ``seed_history``.

        Args:
            seed_history: Initial history window of shape ``(B, history_steps, num_visible)``.
            num_future_steps: Number of future frames to generate (>= 1).
            num_gibbs_steps: Conditional Gibbs steps per generated frame.
            threshold: Binarization threshold for feeding predicted frames back.
            seed: Optional base random seed.

        Returns:
            Predicted frame probabilities of shape ``(B, num_future_steps, num_visible)``.
        """
        if num_future_steps <= 0:
            raise ValueError("num_future_steps must be a positive integer.")
        if seed_history.ndim != 3:
            raise ValueError(
                f"seed_history must be 3-D (B, history_steps, num_visible), "
                f"got {seed_history.ndim}-D."
            )
        # Validate dimensions
        self._flatten_history(seed_history)

        cur_hist = seed_history.to(device=self.device, dtype=self.visible_weights.dtype).clone()
        outputs = []

        with torch.no_grad():
            for step in range(num_future_steps):
                step_seed = None if seed is None else seed + step
                next_prob = self.predict_next(
                    cur_hist,
                    num_gibbs_steps=num_gibbs_steps,
                    return_probs=True,
                    seed=step_seed,
                )
                outputs.append(next_prob)
                next_bin = (next_prob >= threshold).to(dtype=cur_hist.dtype).unsqueeze(1)
                if self.history_steps == 1:
                    cur_hist = next_bin
                else:
                    cur_hist = torch.cat([cur_hist[:, 1:, :], next_bin], dim=1)

        return torch.stack(outputs, dim=1)