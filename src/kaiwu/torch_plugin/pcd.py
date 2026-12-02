# -*- coding: utf-8 -*-
# Copyright (C) 2022-2025 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Persistent Contrastive Divergence (PCD) and Fast PCD trainers for RBMs.

Implements Tieleman (ICML 2008) Persistent Contrastive Divergence and
Tieleman & Hinton (ICML 2009) Fast PCD with decaying fast weights for
``RestrictedBoltzmannMachine`` and ``GaussianBernoulliRestrictedBoltzmannMachine``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple, Union

import torch

from .gbrbm import GaussianBernoulliRestrictedBoltzmannMachine
from .restricted_boltzmann_machine import RestrictedBoltzmannMachine

SupportedRBM = Union[
    RestrictedBoltzmannMachine,
    GaussianBernoulliRestrictedBoltzmannMachine,
]


@dataclass(frozen=True)
class PCDConfig:
    """Configuration for Persistent Contrastive Divergence training.

    Attributes:
        num_particles: Number of persistent fantasy Markov chains.
        k_steps: Number of block-Gibbs steps per training update (PCD-k).
        fast_lr: Learning rate for Fast PCD auxiliary weights (0.0 disables FPCD).
        fast_decay: Multiplicative decay factor in ``[0, 1)`` for fast weights.
        seed: Optional random seed for reproducible fantasy chain updates.
    """

    num_particles: int = 64
    k_steps: int = 1
    fast_lr: float = 0.0
    fast_decay: float = 0.95
    seed: Optional[int] = None


class PersistentContrastiveDivergence:
    """Stateful PCD / Fast-PCD negative-phase trainer for RBM and GBRBM models.

    Maintains a persistent bank of fantasy particles across mini-batches so the
    negative-phase Markov chain mixes much better than standard CD-k.

    Args:
        model: A ``RestrictedBoltzmannMachine`` or
            ``GaussianBernoulliRestrictedBoltzmannMachine`` instance.
        config: Optional ``PCDConfig``. Defaults to ``PCDConfig()``.
    """

    def __init__(
        self,
        model: SupportedRBM,
        config: Optional[PCDConfig] = None,
    ) -> None:
        if not isinstance(
            model,
            (
                RestrictedBoltzmannMachine,
                GaussianBernoulliRestrictedBoltzmannMachine,
            ),
        ):
            raise TypeError(
                "model must be a RestrictedBoltzmannMachine or "
                "GaussianBernoulliRestrictedBoltzmannMachine."
            )

        cfg = config if config is not None else PCDConfig()
        if cfg.num_particles <= 0:
            raise ValueError("num_particles must be a positive integer.")
        if cfg.k_steps <= 0:
            raise ValueError("k_steps must be a positive integer.")
        if cfg.fast_lr < 0.0:
            raise ValueError("fast_lr must be non-negative.")
        if not 0.0 <= cfg.fast_decay < 1.0:
            raise ValueError("fast_decay must be in [0.0, 1.0).")

        self.model = model
        self.config = cfg
        self._is_gbrbm = isinstance(
            model, GaussianBernoulliRestrictedBoltzmannMachine
        )
        if self._is_gbrbm and not model.is_visible_gaussian:
            raise ValueError(
                "GBRBM with is_visible_gaussian=False is not supported by PCD."
            )
        if self._is_gbrbm and cfg.fast_lr > 0.0:
            raise ValueError("Fast PCD (fast_lr > 0) is only supported for binary RBM.")

        self._generator: Optional[torch.Generator] = None
        if cfg.seed is not None:
            self._generator = torch.Generator(device=model.device)
            self._generator.manual_seed(cfg.seed)

        self.fantasy_visible: torch.Tensor = torch.empty(0)
        self.fast_quadratic: Optional[torch.Tensor] = None
        self.fast_linear: Optional[torch.Tensor] = None
        self.step_count: int = 0
        self.reset_particles()

    def _model_dtype(self) -> torch.dtype:
        return self.model.quadratic_coef.dtype

    def reset_particles(
        self,
        initial_visible: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Initialize or reset the persistent fantasy visible states and fast weights."""
        device = self.model.device
        dtype = self._model_dtype()
        shape = (self.config.num_particles, self.model.num_visible)

        with torch.no_grad():
            if initial_visible is not None:
                init = initial_visible.detach().to(device=device, dtype=dtype)
                if init.shape != shape:
                    raise ValueError(
                        f"initial_visible must have shape {shape}, got {tuple(init.shape)}."
                    )
                self.fantasy_visible = init.clone()
            elif self._is_gbrbm:
                self.fantasy_visible = torch.randn(
                    shape,
                    generator=self._generator,
                    device=device,
                    dtype=dtype,
                )
            else:
                draws = torch.rand(
                    shape,
                    generator=self._generator,
                    device=device,
                    dtype=dtype,
                )
                self.fantasy_visible = (draws < 0.5).to(dtype=dtype)

            if not self._is_gbrbm and self.config.fast_lr > 0.0:
                self.fast_quadratic = torch.zeros_like(self.model.quadratic_coef)
                self.fast_linear = torch.zeros_like(self.model.linear_bias)
            else:
                self.fast_quadratic = None
                self.fast_linear = None

        return self.fantasy_visible

    def sample_negative(
        self,
        k_steps: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Advance persistent fantasy particles by ``k_steps`` block-Gibbs transitions.

        Returns:
            Tuple ``(v_neg, h_neg, s_neg)`` where ``s_neg = [v_neg, h_neg]``.
        """
        steps = self.config.k_steps if k_steps is None else int(k_steps)
        if steps <= 0:
            raise ValueError("k_steps must be a positive integer.")

        device = self.model.device
        dtype = self._model_dtype()
        v_cur = self.fantasy_visible.to(device=device, dtype=dtype)

        with torch.no_grad():
            if self._is_gbrbm:
                gbrbm = self.model
                num_v = gbrbm.num_visible
                for _ in range(steps):
                    s_all = gbrbm.infer_from_gaussian(v_cur, binarize=True)
                    h_bin = s_all[:, num_v:]
                    s_all = gbrbm.infer_from_bernoulli(h_bin, no_random=False)
                    v_cur = s_all[:, :num_v]
                # Use conditional Bernoulli probabilities for lower-variance negative phase
                final_all = gbrbm.infer_from_gaussian(v_cur, binarize=False)
                h_neg = final_all[:, num_v:]
                s_neg = final_all.detach()
            else:
                rbm = self.model
                w_eff = rbm.quadratic_coef.detach()
                b_eff = rbm.linear_bias.detach()
                if self.fast_quadratic is not None and self.fast_linear is not None:
                    w_eff = w_eff + self.fast_quadratic
                    b_eff = b_eff + self.fast_linear

                bv_eff = b_eff[: rbm.num_visible]
                bh_eff = b_eff[rbm.num_visible :]

                for _ in range(steps):
                    h_prob = torch.sigmoid(v_cur @ w_eff + bh_eff)
                    h_rand = torch.rand(
                        h_prob.shape,
                        generator=self._generator,
                        device=device,
                        dtype=dtype,
                    )
                    h_bin = (h_rand < h_prob).to(dtype=dtype)

                    v_prob = torch.sigmoid(h_bin @ w_eff.t() + bv_eff)
                    v_rand = torch.rand(
                        v_prob.shape,
                        generator=self._generator,
                        device=device,
                        dtype=dtype,
                    )
                    v_cur = (v_rand < v_prob).to(dtype=dtype)

                # Rao-Blackwellized hidden expectation under model weights
                h_neg = torch.sigmoid(
                    v_cur @ rbm.quadratic_coef.detach() + rbm.hidden_bias.detach()
                )
                s_neg = torch.cat([v_cur, h_neg], dim=1).detach()

            self.fantasy_visible = v_cur.detach()
            self.step_count += 1

        return self.fantasy_visible, h_neg.detach(), s_neg

    def step_loss(self, visible_batch: torch.Tensor) -> torch.Tensor:
        """Compute the differentiable PCD objective for one mini-batch.

        Calling ``loss.backward()`` populates parameter gradients matching the
        PCD negative log-likelihood gradient estimate.
        """
        device = self.model.device
        dtype = self._model_dtype()
        v_pos = visible_batch.to(device=device, dtype=dtype)
        _, _, s_neg = self.sample_negative()

        if self._is_gbrbm:
            pos_energy = self.model.positive_phase_energy_expectation(v_pos).mean()
            neg_energy = self.model.energy(s_neg, enable_grad=True).mean()
            return pos_energy - neg_energy

        s_pos = self.model.get_hidden(v_pos, requires_grad=False, bernoulli=False)
        return self.model.objective(s_pos.detach(), s_neg)

    def update_fast_weights(self) -> None:
        """Update Fast PCD auxiliary weights after ``loss.backward()``.

        Applies multiplicative decay followed by a fast gradient step using the
        current gradients on ``quadratic_coef`` and ``linear_bias``.
        """
        if self.fast_quadratic is None or self.fast_linear is None:
            return
        w_grad = self.model.quadratic_coef.grad
        b_grad = self.model.linear_bias.grad
        if w_grad is None or b_grad is None:
            raise RuntimeError(
                "Call loss.backward() before update_fast_weights()."
            )

        with torch.no_grad():
            self.fast_quadratic.mul_(self.config.fast_decay).add_(
                w_grad, alpha=-self.config.fast_lr
            )
            self.fast_linear.mul_(self.config.fast_decay).add_(
                b_grad, alpha=-self.config.fast_lr
            )