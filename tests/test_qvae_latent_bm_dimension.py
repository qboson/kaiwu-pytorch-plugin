# -*- coding: utf-8 -*-
# Copyright (C) 2022-2026 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for QVAE latent-dimension vs BM node-count validation (Issue #361)."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from kaiwu.torch_plugin import (
    BoltzmannMachine,
    QVAE,
    RestrictedBoltzmannMachine,
)
from kaiwu.torch_plugin.bm.gbrbm import GaussianBernoulliRestrictedBoltzmannMachine


def _make_dummy_sampler():
    """Return a deterministic sampler yielding valid spin rows of the required width."""
    return SimpleNamespace(
        solve=lambda ising_matrix: np.ones((2, ising_matrix.shape[0]), dtype=np.float32)
    )


def _make_config(num_latent_units=4, loss_type="bernoulli"):
    return SimpleNamespace(
        num_latent_units=num_latent_units,
        loss_type=loss_type,
        dist_beta=1.0,
        kl_beta=1e-3,
        weight_decay=0.01,
    )


def _make_qvae_kwargs(input_dim=6, latent_dim=4):
    return {
        "input_dimension": input_dim,
        "activation_fct": None,
        "config": _make_config(num_latent_units=latent_dim),
        "encoder": nn.Linear(input_dim, latent_dim),
        "decoder": nn.Linear(latent_dim, input_dim),
        "sampler": _make_dummy_sampler(),
    }


@pytest.mark.parametrize(
    ("latent_dim", "bm_factory", "expected_bm_nodes"),
    [
        (8, lambda: RestrictedBoltzmannMachine(2, 2), 4),
        (4, lambda: RestrictedBoltzmannMachine(3, 3), 6),
        (6, lambda: BoltzmannMachine(num_nodes=4), 4),
        (3, lambda: BoltzmannMachine(num_nodes=5), 5),
        (6, lambda: GaussianBernoulliRestrictedBoltzmannMachine(2, 2), 4),
    ],
)
def test_qvae_rejects_mismatched_injected_bm(latent_dim, bm_factory, expected_bm_nodes):
    """Injecting a BM whose num_nodes != num_latent_units must raise ValueError at init."""
    kwargs = _make_qvae_kwargs(input_dim=6, latent_dim=latent_dim)
    with pytest.raises(ValueError) as exc_info:
        QVAE(**kwargs, bm=bm_factory())

    message = str(exc_info.value)
    assert str(expected_bm_nodes) in message
    assert str(latent_dim) in message


def test_qvae_rejects_mismatched_subclass_created_bm():
    """A subclass whose _create_bm() returns a wrong-sized BM must raise ValueError."""

    class _BadBMQVAE(QVAE):
        def _create_encoder(self):
            return nn.Linear(6, 8)

        def _create_decoder(self):
            return nn.Linear(8, 6)

        def _create_bm(self):
            return RestrictedBoltzmannMachine(2, 2)

        def _create_sampler(self, sampler_type):
            del sampler_type
            return _make_dummy_sampler()

    with pytest.raises(ValueError) as exc_info:
        _BadBMQVAE(
            input_dimension=6,
            activation_fct=None,
            config=_make_config(num_latent_units=8),
        )

    message = str(exc_info.value)
    assert "4" in message
    assert "8" in message


def test_qvae_allows_subclass_without_bm_or_without_num_nodes():
    """Subclasses producing bm=None or a mock BM without num_nodes keep prior behavior."""

    class _NoBMQVAE(QVAE):
        def _create_encoder(self):
            return nn.Linear(6, 4)

        def _create_decoder(self):
            return nn.Linear(4, 6)

        def _create_bm(self):
            return None

        def _create_sampler(self, sampler_type):
            del sampler_type
            return _make_dummy_sampler()

    no_bm_model = _NoBMQVAE(
        input_dimension=6,
        activation_fct=None,
        config=_make_config(num_latent_units=4),
    )
    assert no_bm_model.bm is None

    class _OpaqueBM(nn.Module):
        """Mock BM module without a num_nodes attribute."""

        def forward(self, states):
            """Sum spin states along the last axis."""
            return states.sum(dim=-1)

    kwargs = _make_qvae_kwargs(input_dim=6, latent_dim=4)
    opaque_model = QVAE(**kwargs, bm=_OpaqueBM())
    assert isinstance(opaque_model.bm, _OpaqueBM)


@pytest.mark.parametrize(
    "bm_factory",
    [
        lambda: RestrictedBoltzmannMachine(2, 2),
        lambda: BoltzmannMachine(num_nodes=4),
    ],
)
def test_qvae_matching_bm_trains_cleanly(bm_factory):
    """A matching BM constructs, computes forward/loss, and backpropagates cleanly."""
    kwargs = _make_qvae_kwargs(input_dim=6, latent_dim=4)
    model = QVAE(**kwargs, bm=bm_factory())
    x = torch.full((3, 6), 0.5)

    recon_x, posterior, q_logits, zeta = model(x)
    assert recon_x.shape == (3, 6)
    assert q_logits.shape == (3, 4)
    assert zeta.shape == (3, 4)

    loss = model.loss(x, recon_x, posterior)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.encoder.weight.grad is not None
    assert model.decoder.weight.grad is not None
