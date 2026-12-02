# -*- coding: utf-8 -*-
# Copyright (C) 2022-2025 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Classification Restricted Boltzmann Machine (ClassRBM).

Implements the Larochelle & Bengio (ICML 2008) discriminative, generative, and
hybrid Classification RBM modeling the joint energy ``E(v, y, h)`` over binary
visible features ``v``, one-hot class labels ``y``, and binary hidden units ``h``.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class ClassificationRBM(nn.Module):
    """Joint energy-based RBM for classification and class-conditional generation.

    Energy function::

        E(v, y, h) = -v^T b_v - e_y^T b_y - h^T b_h - v^T W h - e_y^T U h

    Because ``y`` is a 1-of-C categorical variable, the exact posterior
    ``P(y | v)`` is analytically tractable via closed-form hidden marginalization.

    Args:
        num_visible: Number of binary visible feature units.
        num_hidden: Number of binary hidden units.
        num_classes: Number of target classes (must be >= 2).
        device: Optional target ``torch.device``.
    """

    def __init__(
        self,
        num_visible: int,
        num_hidden: int,
        num_classes: int,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        if num_visible <= 0:
            raise ValueError("num_visible must be a positive integer.")
        if num_hidden <= 0:
            raise ValueError("num_hidden must be a positive integer.")
        if num_classes < 2:
            raise ValueError("num_classes must be at least 2.")

        self.num_visible = int(num_visible)
        self.num_hidden = int(num_hidden)
        self.num_classes = int(num_classes)
        self.device = (
            device
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.visible_weights = nn.Parameter(
            torch.randn(self.num_visible, self.num_hidden, device=self.device) * 0.01
        )
        self.class_weights = nn.Parameter(
            torch.randn(self.num_classes, self.num_hidden, device=self.device) * 0.01
        )
        self.visible_bias = nn.Parameter(
            torch.zeros(self.num_visible, device=self.device)
        )
        self.class_bias = nn.Parameter(
            torch.zeros(self.num_classes, device=self.device)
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

    def energy(
        self,
        visible: torch.Tensor,
        labels: torch.Tensor,
        hidden: torch.Tensor,
    ) -> torch.Tensor:
        """Compute joint energy ``E(v, y, h)`` for a batch of states.

        Args:
            visible: Tensor of shape ``(B, num_visible)``.
            labels: Integer class indices of shape ``(B,)``.
            hidden: Tensor of shape ``(B, num_hidden)``.

        Returns:
            Energy tensor of shape ``(B,)``.
        """
        v = visible.to(device=self.device, dtype=self.visible_weights.dtype)
        y = labels.to(device=self.device, dtype=torch.long)
        h = hidden.to(device=self.device, dtype=self.visible_weights.dtype)

        vis_term = v @ self.visible_bias
        cls_term = self.class_bias[y]
        hid_term = h @ self.hidden_bias
        vh_term = torch.sum((v @ self.visible_weights) * h, dim=-1)
        yh_term = torch.sum(self.class_weights[y] * h, dim=-1)
        return -(vis_term + cls_term + hid_term + vh_term + yh_term)

    def free_energy(
        self,
        visible: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """Compute exact free energy ``F(v, y) = -log sum_h exp(-E(v, y, h))``."""
        v = visible.to(device=self.device, dtype=self.visible_weights.dtype)
        y = labels.to(device=self.device, dtype=torch.long)

        hidden_pre = v @ self.visible_weights + self.class_weights[y] + self.hidden_bias
        return -(
            v @ self.visible_bias
            + self.class_bias[y]
            + F.softplus(hidden_pre).sum(dim=-1)
        )

    def class_logits(self, visible: torch.Tensor) -> torch.Tensor:
        """Compute exact unnormalized log-posterior logits over all classes.

        Returns:
            Tensor of shape ``(B, num_classes)`` such that
            ``softmax(class_logits(v), dim=-1) == P(y | v)``.
        """
        v = visible.to(device=self.device, dtype=self.visible_weights.dtype)
        # (B, 1, H) + (1, C, H) -> (B, C, H)
        base_hidden = (v @ self.visible_weights + self.hidden_bias).unsqueeze(1)
        all_hidden = base_hidden + self.class_weights.unsqueeze(0)
        return self.class_bias.unsqueeze(0) + F.softplus(all_hidden).sum(dim=-1)

    def predict_proba(self, visible: torch.Tensor) -> torch.Tensor:
        """Compute exact analytical class probabilities ``P(y | v)``."""
        return F.softmax(self.class_logits(visible), dim=-1)

    def predict(self, visible: torch.Tensor) -> torch.Tensor:
        """Predict most likely class indices ``argmax_y P(y | v)``."""
        return torch.argmax(self.class_logits(visible), dim=-1)

    def discriminative_loss(
        self,
        visible: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """Exact negative conditional log-likelihood ``-mean log P(y | v)``."""
        y = labels.to(device=self.device, dtype=torch.long)
        return F.cross_entropy(self.class_logits(visible), y)

    def _gibbs_step(
        self,
        visible: torch.Tensor,
        labels: torch.Tensor,
        generator: Optional[torch.Generator] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one joint block-Gibbs step ``(v, y) -> h -> (v', y')``."""
        h_prob = torch.sigmoid(
            visible @ self.visible_weights
            + self.class_weights[labels]
            + self.hidden_bias
        )
        h_draw = torch.rand(
            h_prob.shape,
            generator=generator,
            device=self.device,
            dtype=h_prob.dtype,
        )
        h_sample = (h_draw < h_prob).to(dtype=h_prob.dtype)

        v_prob = torch.sigmoid(h_sample @ self.visible_weights.t() + self.visible_bias)
        v_draw = torch.rand(
            v_prob.shape,
            generator=generator,
            device=self.device,
            dtype=v_prob.dtype,
        )
        v_next = (v_draw < v_prob).to(dtype=v_prob.dtype)

        y_logits = h_sample @ self.class_weights.t() + self.class_bias
        y_probs = F.softmax(y_logits, dim=-1)
        y_next = torch.multinomial(y_probs, num_samples=1, generator=generator).squeeze(1)
        return v_next, y_next

    def generative_cd_loss(
        self,
        visible: torch.Tensor,
        labels: torch.Tensor,
        k_steps: int = 1,
        seed: Optional[int] = None,
    ) -> torch.Tensor:
        """Compute Rao-Blackwellized Contrastive Divergence (CD-k) joint loss.

        Using ``F(v_pos, y_pos).mean() - F(v_neg, y_neg).mean()`` yields the
        exact expected CD-k gradient over hidden units for all parameters.
        """
        if k_steps <= 0:
            raise ValueError("k_steps must be a positive integer.")

        v_pos = visible.to(device=self.device, dtype=self.visible_weights.dtype)
        y_pos = labels.to(device=self.device, dtype=torch.long)

        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device)
            generator.manual_seed(seed)

        with torch.no_grad():
            v_neg = v_pos.clone()
            y_neg = y_pos.clone()
            for _ in range(k_steps):
                v_neg, y_neg = self._gibbs_step(v_neg, y_neg, generator=generator)

        return (
            self.free_energy(v_pos, y_pos).mean()
            - self.free_energy(v_neg.detach(), y_neg.detach()).mean()
        )

    def hybrid_loss(
        self,
        visible: torch.Tensor,
        labels: torch.Tensor,
        gen_weight: float = 0.1,
        k_steps: int = 1,
        seed: Optional[int] = None,
    ) -> torch.Tensor:
        """Compute Larochelle & Bengio hybrid loss ``L_disc + gen_weight * L_gen``."""
        if gen_weight < 0.0:
            raise ValueError("gen_weight must be non-negative.")

        disc = self.discriminative_loss(visible, labels)
        if gen_weight == 0.0:
            return disc
        gen = self.generative_cd_loss(visible, labels, k_steps=k_steps, seed=seed)
        return disc + gen_weight * gen

    def generate_from_class(
        self,
        class_labels: torch.Tensor,
        num_steps: int = 50,
        return_probs: bool = True,
        seed: Optional[int] = None,
    ) -> torch.Tensor:
        """Sample visible configurations conditioned on fixed target class labels."""
        if num_steps <= 0:
            raise ValueError("num_steps must be a positive integer.")

        y = torch.as_tensor(class_labels, device=self.device, dtype=torch.long).flatten()
        if y.numel() == 0:
            raise ValueError("class_labels must not be empty.")
        if bool(torch.any((y < 0) | (y >= self.num_classes))):
            raise ValueError(
                f"class_labels must be in [0, {self.num_classes - 1}]."
            )

        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device)
            generator.manual_seed(seed)

        dtype = self.visible_weights.dtype
        with torch.no_grad():
            v = (
                torch.rand(
                    (y.numel(), self.num_visible),
                    generator=generator,
                    device=self.device,
                    dtype=dtype,
                )
                < 0.5
            ).to(dtype=dtype)

            v_prob = v
            for _ in range(num_steps):
                h_prob = torch.sigmoid(
                    v @ self.visible_weights + self.class_weights[y] + self.hidden_bias
                )
                h_draw = torch.rand(
                    h_prob.shape,
                    generator=generator,
                    device=self.device,
                    dtype=dtype,
                )
                h = (h_draw < h_prob).to(dtype=dtype)

                v_prob = torch.sigmoid(h @ self.visible_weights.t() + self.visible_bias)
                v_draw = torch.rand(
                    v_prob.shape,
                    generator=generator,
                    device=self.device,
                    dtype=dtype,
                )
                v = (v_draw < v_prob).to(dtype=dtype)

            return v_prob if return_probs else v