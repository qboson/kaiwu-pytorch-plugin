# -*- coding: utf-8 -*-
# Copyright (C) 2022-2026 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Quantum-Assisted Generative Adversarial Network (QGAN) module.

``QGAN`` pairs a PyTorch generator and discriminator with a learnable
Boltzmann-machine latent prior (``RestrictedBoltzmannMachine``,
``BoltzmannMachine``, or ``GaussianBernoulliRestrictedBoltzmannMachine``)
sampled through any Kaiwu SDK optimizer such as simulated annealing or a
Coherent Ising Machine (CIM).

Beyond standard adversarial updates for the discriminator and generator,
``QGAN.prior_loss`` adapts the Boltzmann prior toward high-scoring latent
configurations via discriminator-guided Boltzmann importance weighting, or
against caller-supplied positive latent states.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

from ..bm.abstract_boltzmann_machine import AbstractBoltzmannMachine

__all__ = ["QGAN", "QGANConfig"]

_VALID_LOSS_TYPES = ("bce", "wgan", "hinge")


@dataclass
class QGANConfig:
    """Configuration for :class:`QGAN`.

    Attributes:
        loss_type: Adversarial objective family: ``"bce"``, ``"wgan"``, or
            ``"hinge"``.
        prior_temperature: Strictly positive temperature used to turn
            discriminator scores into Boltzmann weights during adversarial
            prior updates.
        gp_weight: Non-negative WGAN-GP gradient-penalty coefficient. Applied
            only when ``loss_type == "wgan"`` and ``gp_weight > 0``.
        prior_weight_decay: Non-negative L2 regularization coefficient on the
            Boltzmann prior's ``quadratic_coef`` and ``linear_bias``.
        use_visible_only: If ``True``, feed only the first ``prior.num_visible``
            units of sampled prior states into ``generator`` while keeping full
            states for Boltzmann energy evaluation.
        real_label: Target label for real samples in ``"bce"`` mode (supports
            one-sided label smoothing such as ``0.9``).
        fake_label: Target label for generated samples in ``"bce"`` mode.
    """

    loss_type: str = "bce"
    prior_temperature: float = 1.0
    gp_weight: float = 0.0
    prior_weight_decay: float = 0.0
    use_visible_only: bool = False
    real_label: float = 1.0
    fake_label: float = 0.0

    def __post_init__(self) -> None:
        if self.loss_type not in _VALID_LOSS_TYPES:
            choices = ", ".join(_VALID_LOSS_TYPES)
            raise ValueError(
                f"loss_type must be one of ({choices}), got {self.loss_type!r}"
            )
        self.prior_temperature = float(self.prior_temperature)
        if not math.isfinite(self.prior_temperature) or self.prior_temperature <= 0.0:
            raise ValueError("prior_temperature must be a finite positive number")
        self.gp_weight = float(self.gp_weight)
        if not math.isfinite(self.gp_weight) or self.gp_weight < 0.0:
            raise ValueError("gp_weight must be a finite non-negative number")
        self.prior_weight_decay = float(self.prior_weight_decay)
        if (
            not math.isfinite(self.prior_weight_decay)
            or self.prior_weight_decay < 0.0
        ):
            raise ValueError("prior_weight_decay must be a finite non-negative number")
        self.real_label = float(self.real_label)
        self.fake_label = float(self.fake_label)
        if not math.isfinite(self.real_label) or not math.isfinite(self.fake_label):
            raise ValueError("real_label and fake_label must be finite numbers")
        self.use_visible_only = bool(self.use_visible_only)


def _validate_positive_batch_size(batch_size: int) -> int:
    """Validate that a requested batch size is a strict positive integer."""
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")
    return batch_size


def _validate_non_empty_batch(tensor: torch.Tensor, name: str) -> None:
    """Validate that ``tensor`` has a non-empty leading batch dimension."""
    if tensor.ndim == 0 or tensor.shape[0] == 0:
        raise ValueError(f"{name} must be a non-empty batch")


def _flatten_scores(scores: torch.Tensor, batch_size: int) -> torch.Tensor:
    """Normalize discriminator outputs of shape ``(B,)`` or ``(B, 1)`` to ``(B,)``."""
    if scores.ndim == 1 and scores.shape[0] == batch_size:
        return scores
    if scores.ndim == 2 and scores.shape == (batch_size, 1):
        return scores.squeeze(-1)
    raise ValueError(
        f"discriminator must return shape ({batch_size},) or ({batch_size}, 1), "
        f"got {tuple(scores.shape)}"
    )


class QGAN(nn.Module):
    """Quantum-Assisted Generative Adversarial Network with a Boltzmann prior.

    Args:
        prior: Learnable Boltzmann machine (subclass of
            :class:`AbstractBoltzmannMachine`) defining the latent prior.
        generator: PyTorch module mapping prior latent states to data space.
        discriminator: PyTorch module scoring real or generated samples.
        sampler: Optional Kaiwu SDK optimizer (e.g.
            ``SimulatedAnnealingOptimizer`` or ``CIMOptimizer``) used to sample
            from ``prior``. Required when calling :meth:`sample_prior` or loss
            helpers without pre-sampled states.
        config: Optional :class:`QGANConfig`. Defaults to ``QGANConfig()``.
        device: Optional target device. When omitted, inferred from module
            parameters.
        dtype: Optional target floating-point dtype. When omitted, inferred
            from module parameters.

    Raises:
        TypeError: If ``prior``, ``generator``, or ``discriminator`` does not
            satisfy its required base class.
        ValueError: If ``config.use_visible_only`` is ``True`` but ``prior``
            does not expose a ``num_visible`` attribute.
    """

    def __init__(
        self,
        prior: AbstractBoltzmannMachine,
        generator: nn.Module,
        discriminator: nn.Module,
        sampler: Any | None = None,
        config: QGANConfig | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(prior, AbstractBoltzmannMachine):
            raise TypeError("prior must be an instance of AbstractBoltzmannMachine")
        if not isinstance(generator, nn.Module):
            raise TypeError("generator must be an instance of torch.nn.Module")
        if not isinstance(discriminator, nn.Module):
            raise TypeError("discriminator must be an instance of torch.nn.Module")

        self.config = config if config is not None else QGANConfig()
        if self.config.use_visible_only and not hasattr(prior, "num_visible"):
            raise ValueError(
                "use_visible_only=True requires a prior with a num_visible attribute"
            )

        self.prior = prior
        self.generator = generator
        self.discriminator = discriminator
        self.sampler = sampler
        self._last_stats: dict[str, float] = {}

        first_param = next(self.parameters(), None)
        if first_param is not None:
            self.device = first_param.device
            self.dtype = first_param.dtype
        else:
            self.device = prior.device
            self.dtype = torch.float32

        if device is not None or dtype is not None:
            self.to(
                device=torch.device(device) if device is not None else None,
                dtype=dtype,
            )

    def _apply(self, fn, recurse: bool = True) -> QGAN:
        """Keep ``self.device`` and ``self.dtype`` synchronized on module moves."""
        module = super()._apply(fn, recurse)
        parameter = next(self.parameters(), None)
        if parameter is not None:
            self.device = parameter.device
            self.dtype = parameter.dtype
        return module

    def extract_latent(self, prior_states: torch.Tensor) -> torch.Tensor:
        """Extract the generator input vector from full Boltzmann prior states.

        Args:
            prior_states: Full state tensor of shape ``(B, prior.num_nodes)``.

        Returns:
            torch.Tensor: Visible slice when ``config.use_visible_only`` is
            enabled, otherwise ``prior_states`` unchanged.
        """
        if self.config.use_visible_only:
            return prior_states[:, : self.prior.num_visible]
        return prior_states

    def _draw_single_pool(self) -> torch.Tensor:
        """Draw one non-empty spin pool from ``self.prior`` via ``self.sampler``."""
        if self.sampler is None:
            raise ValueError("QGAN requires a sampler to sample from the prior")
        pool = self.prior.sample(self.sampler)
        pool = pool.detach().to(device=self.device, dtype=self.dtype)
        if pool.ndim != 2 or pool.shape[0] == 0:
            raise RuntimeError(
                "Sampler returned an empty or non-2D spin pool with shape "
                f"{tuple(pool.shape)}"
            )
        return pool

    def sample_prior(
        self,
        batch_size: int | None = None,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Sample full latent states from the Boltzmann machine prior.

        Args:
            batch_size: Desired number of samples. When ``None``, returns the
                single pool produced by one ``prior.sample(sampler)`` call.
            generator: Optional CPU :class:`torch.Generator` used when
                subsampling a larger solver pool to ``batch_size`` rows.

        Returns:
            torch.Tensor: Detached prior states on ``self.device`` with
            ``self.dtype``.

        Raises:
            ValueError: If ``sampler`` is ``None`` or ``batch_size`` is not a
                positive integer.
            RuntimeError: If the sampler returns an empty or malformed pool.
        """
        if batch_size is not None:
            batch_size = _validate_positive_batch_size(batch_size)

        first_pool = self._draw_single_pool()
        if batch_size is None:
            return first_pool

        pools = [first_pool]
        collected = first_pool.shape[0]
        while collected < batch_size:
            extra = self._draw_single_pool()
            pools.append(extra)
            collected += extra.shape[0]

        combined = pools[0] if len(pools) == 1 else torch.cat(pools, dim=0)
        if combined.shape[0] == batch_size:
            return combined

        perm = torch.randperm(combined.shape[0], generator=generator)[:batch_size]
        return combined.index_select(0, perm.to(device=combined.device))

    def forward(self, prior_states: torch.Tensor) -> torch.Tensor:
        """Map Boltzmann prior states through the generator.

        Args:
            prior_states: Full Boltzmann states of shape ``(B, num_nodes)``.

        Returns:
            torch.Tensor: Generated samples produced by ``self.generator``.
        """
        states = prior_states.to(device=self.device, dtype=self.dtype)
        return self.generator(self.extract_latent(states))

    def generate(
        self,
        num_samples: int | None = None,
        *,
        return_prior_states: bool = False,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Sample from the Boltzmann prior and generate data-space samples.

        Args:
            num_samples: Number of samples to generate. When ``None``, uses the
                native batch size returned by one sampler call.
            return_prior_states: If ``True``, return ``(generated, prior_states)``.
            generator: Optional :class:`torch.Generator` forwarded to
                :meth:`sample_prior`.

        Returns:
            Generated tensor, or ``(generated, prior_states)`` when
            ``return_prior_states=True``.
        """
        prior_states = self.sample_prior(batch_size=num_samples, generator=generator)
        generated = self.forward(prior_states)
        if return_prior_states:
            return generated, prior_states
        return generated

    def gradient_penalty(
        self,
        real_data: torch.Tensor,
        fake_data: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the two-sided WGAN-GP gradient penalty.

        Args:
            real_data: Real data batch of shape ``(B, ...)``.
            fake_data: Generated data batch matching ``real_data.shape``.

        Returns:
            torch.Tensor: Scalar gradient penalty ``E[(||grad D(x_hat)||_2 - 1)^2]``.

        Raises:
            ValueError: If batches are empty or have mismatched shapes.
        """
        _validate_non_empty_batch(real_data, "real_data")
        if real_data.shape != fake_data.shape:
            raise ValueError(
                f"real_data shape {tuple(real_data.shape)} must match "
                f"fake_data shape {tuple(fake_data.shape)}"
            )

        real = real_data.detach().to(device=self.device, dtype=self.dtype)
        fake = fake_data.detach().to(device=self.device, dtype=self.dtype)
        batch_size = real.shape[0]
        alpha_shape = (batch_size,) + (1,) * (real.ndim - 1)
        alpha = torch.rand(alpha_shape, device=self.device, dtype=self.dtype)
        interpolates = (alpha * real + (1.0 - alpha) * fake).requires_grad_(True)

        interp_scores = _flatten_scores(self.discriminator(interpolates), batch_size)
        gradients = torch.autograd.grad(
            outputs=interp_scores.sum(),
            inputs=interpolates,
            create_graph=True,
            retain_graph=True,
        )[0]
        flat_grads = gradients.reshape(batch_size, -1)
        grad_norms = torch.sqrt(torch.sum(flat_grads.square(), dim=1) + 1e-12)
        return ((grad_norms - 1.0) ** 2).mean()

    def discriminator_loss(
        self,
        real_data: torch.Tensor,
        fake_data: torch.Tensor | None = None,
        *,
        prior_states: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute the discriminator loss for one training step.

        Fake samples are always detached so gradients update only
        ``self.discriminator``.

        Args:
            real_data: Batch of real samples of shape ``(B, ...)``.
            fake_data: Optional pre-generated fake samples. When omitted,
                samples are generated from ``prior_states`` (or newly sampled
                from ``self.prior``).
            prior_states: Optional pre-sampled prior states used when
                ``fake_data`` is ``None``.

        Returns:
            torch.Tensor: Scalar discriminator loss.

        Raises:
            ValueError: If ``real_data`` is empty or discriminator outputs have
                an unexpected shape.
        """
        _validate_non_empty_batch(real_data, "real_data")
        real = real_data.to(device=self.device, dtype=self.dtype)
        batch_size = real.shape[0]

        if fake_data is None:
            if prior_states is not None:
                _validate_non_empty_batch(prior_states, "prior_states")
            states = (
                self.sample_prior(batch_size=batch_size)
                if prior_states is None
                else prior_states.detach().to(device=self.device, dtype=self.dtype)
            )
            with torch.no_grad():
                fake = self.forward(states)
        else:
            _validate_non_empty_batch(fake_data, "fake_data")
            fake = fake_data.detach().to(device=self.device, dtype=self.dtype)

        real_scores = _flatten_scores(self.discriminator(real), batch_size)
        fake_scores = _flatten_scores(self.discriminator(fake), fake.shape[0])

        loss_type = self.config.loss_type
        gp_value: float | None = None
        if loss_type == "bce":
            real_targets = torch.full_like(real_scores, self.config.real_label)
            fake_targets = torch.full_like(fake_scores, self.config.fake_label)
            loss = F.binary_cross_entropy_with_logits(
                real_scores, real_targets
            ) + F.binary_cross_entropy_with_logits(fake_scores, fake_targets)
        elif loss_type == "wgan":
            loss = fake_scores.mean() - real_scores.mean()
            if self.config.gp_weight > 0.0:
                penalty = self.gradient_penalty(real, fake)
                gp_value = float(penalty.detach())
                loss = loss + self.config.gp_weight * penalty
        else:  # hinge
            loss = F.relu(1.0 - real_scores).mean() + F.relu(1.0 + fake_scores).mean()

        self._last_stats["d_loss"] = float(loss.detach())
        self._last_stats["real_score_mean"] = float(real_scores.detach().mean())
        self._last_stats["fake_score_mean"] = float(fake_scores.detach().mean())
        if gp_value is not None:
            self._last_stats["gp"] = gp_value
        return loss

    def generator_loss(
        self,
        batch_size: int | None = None,
        *,
        prior_states: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute the generator adversarial loss for one training step.

        Args:
            batch_size: Number of prior samples to draw when ``prior_states`` is
                omitted.
            prior_states: Optional pre-sampled Boltzmann prior states.

        Returns:
            torch.Tensor: Scalar generator loss.
        """
        if prior_states is not None:
            _validate_non_empty_batch(prior_states, "prior_states")
        states = (
            self.sample_prior(batch_size=batch_size)
            if prior_states is None
            else prior_states.detach().to(device=self.device, dtype=self.dtype)
        )
        fake = self.forward(states)
        fake_scores = _flatten_scores(self.discriminator(fake), fake.shape[0])

        if self.config.loss_type == "bce":
            targets = torch.full_like(fake_scores, self.config.real_label)
            loss = F.binary_cross_entropy_with_logits(fake_scores, targets)
        else:  # wgan or hinge
            loss = -fake_scores.mean()

        self._last_stats["g_loss"] = float(loss.detach())
        self._last_stats["gen_fake_score_mean"] = float(fake_scores.detach().mean())
        return loss

    def _prior_weight_decay_loss(self) -> torch.Tensor | float:
        """Compute optional L2 regularization over the Boltzmann prior weights."""
        if self.config.prior_weight_decay == 0.0:
            return 0.0
        wd: torch.Tensor | float = 0.0
        if hasattr(self.prior, "quadratic_coef"):
            wd = wd + self.config.prior_weight_decay * torch.sum(
                self.prior.quadratic_coef**2
            )
        if hasattr(self.prior, "linear_bias"):
            wd = wd + self.config.prior_weight_decay * 0.5 * torch.sum(
                self.prior.linear_bias**2
            )
        return wd

    def prior_loss(
        self,
        batch_size: int | None = None,
        *,
        prior_states: torch.Tensor | None = None,
        positive_states: torch.Tensor | None = None,
        negative_states: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute the Boltzmann prior energy objective.

        Two modes are supported:

        1. **Explicit positive phase** (``positive_states`` provided): computes
           ``prior.objective(positive_states, negative_states)`` plus optional
           L2 regularization.
        2. **Adversarial importance weighting** (``positive_states`` omitted):
           evaluates ``discriminator(generator(extract_latent(z)))`` under
           ``torch.no_grad()``, converts scores into normalized Boltzmann
           weights ``softmax(scores / prior_temperature)``, and returns the
           weighted positive-phase energy minus the unweighted negative-phase
           energy. Gradients flow exclusively into ``self.prior``.

        Args:
            batch_size: Number of states to sample when states are not supplied.
            prior_states: Candidate full prior states scored by the
                discriminator in adversarial mode.
            positive_states: Explicit full positive-phase states overriding
                adversarial weighting.
            negative_states: Optional pre-sampled negative-phase states drawn
                from ``self.prior``.

        Returns:
            torch.Tensor: Scalar loss differentiable with respect to
            ``self.prior`` parameters.
        """
        if negative_states is not None:
            _validate_non_empty_batch(negative_states, "negative_states")
        neg_states = (
            self.sample_prior(batch_size=batch_size)
            if negative_states is None
            else negative_states.detach().to(device=self.device, dtype=self.dtype)
        )

        if positive_states is not None:
            _validate_non_empty_batch(positive_states, "positive_states")
            pos_states = positive_states.detach().to(
                device=self.device, dtype=self.dtype
            )
            loss = self.prior.objective(pos_states, neg_states)
        else:
            if prior_states is not None:
                _validate_non_empty_batch(prior_states, "prior_states")
            cand_states = (
                self.sample_prior(batch_size=batch_size)
                if prior_states is None
                else prior_states.detach().to(device=self.device, dtype=self.dtype)
            )
            with torch.no_grad():
                fake = self.forward(cand_states)
                scores = _flatten_scores(self.discriminator(fake), fake.shape[0])
                compute_dtype = (
                    torch.float64 if scores.dtype == torch.float64 else torch.float32
                )
                scaled = scores.to(compute_dtype)
                scaled = (scaled - scaled.max()) / self.config.prior_temperature
                weights = torch.softmax(scaled, dim=0).to(cand_states.dtype)

            pos_energy = torch.sum(weights * self.prior(cand_states))
            neg_energy = self.prior(neg_states).mean()
            loss = pos_energy - neg_energy

        loss = loss + self._prior_weight_decay_loss()
        self._last_stats["prior_loss"] = float(loss.detach())
        return loss

    def get_last_stats(self) -> dict[str, float]:
        """Return detached scalar metrics recorded by the latest loss calls."""
        return dict(self._last_stats)
