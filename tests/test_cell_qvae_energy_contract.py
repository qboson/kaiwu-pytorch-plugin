# -*- coding: utf-8 -*-
# Copyright (C) 2022-2026 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for CellQVAE.energy base loss_type contract."""

from __future__ import annotations

import importlib.util
import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from kaiwu.torch_plugin import BoltzmannMachine, QVAE

_MODULE_PATH = (
    Path(__file__).resolve().parents[1] / "example" / "qvae_cell" / "models.py"
)


def _load_cell_models():
    """Load example/qvae_cell/models.py without mutating sys.path."""
    spec = importlib.util.spec_from_file_location(
        "qvae_cell_models_under_test", _MODULE_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_MOD = _load_cell_models()
CellQVAE = _MOD.CellQVAE
QVAEEncoder = _MOD.QVAEEncoder
QVAEDecoder = _MOD.QVAEDecoder


class _CountingEncoder(nn.Module):
    """Minimal deterministic encoder counting forward invocations."""

    def __init__(self, input_dim: int, latent_dim: int) -> None:
        super().__init__()
        self.linear = nn.Linear(input_dim, latent_dim)
        self.calls = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Record call count and project inputs to latent logits."""
        self.calls += 1
        return self.linear(x)


def _build_cell_qvae(
    *,
    loss_type: str = "mse",
    n_batches: int = 0,
    dataset_mean: torch.Tensor | None = None,
) -> tuple[CellQVAE, _CountingEncoder]:
    """Build an offline CellQVAE with deterministic encoder and small BM."""
    input_dim = 6
    latent_dim = 4
    config = SimpleNamespace(
        num_latent_units=latent_dim,
        dist_beta=1.0,
        kl_beta=1.0,
        weight_decay=0.0,
        loss_type=loss_type,
        sampler_type="sa",
    )
    encoder = _CountingEncoder(input_dim=input_dim, latent_dim=latent_dim)
    decoder = QVAEDecoder(
        latent_dim=latent_dim + n_batches,
        hidden_dim=8,
        output_dim=input_dim,
    )
    bm = BoltzmannMachine(num_nodes=latent_dim)
    model = CellQVAE(
        input_dimension=input_dim,
        activation_fct=nn.ReLU(),
        config=config,
        encoder=encoder,
        decoder=decoder,
        bm=bm,
        sampler=object(),
        n_batches=n_batches,
    )
    if dataset_mean is not None:
        model.set_dataset_mean(dataset_mean)
    model.eval()
    return model, encoder


def test_cell_qvae_energy_signature_matches_base_qvae() -> None:
    """CellQVAE.energy exposes the same (self, x, loss_type=None) signature as QVAE."""
    base_sig = inspect.signature(QVAE.energy)
    cell_sig = inspect.signature(CellQVAE.energy)
    assert list(cell_sig.parameters) == list(base_sig.parameters)
    assert cell_sig.parameters["loss_type"].default is None


@pytest.mark.parametrize("loss_type", ["mse", "bernoulli"])
@pytest.mark.parametrize("n_batches", [0, 3])
def test_cell_qvae_energy_allows_omitted_or_none_loss_type(
    loss_type: str,
    n_batches: int,
) -> None:
    """Calling energy(x) or energy(x, None) matches energy(x, configured_loss_type)."""
    mean = torch.full((6,), 0.25) if loss_type == "bernoulli" else None
    model, _ = _build_cell_qvae(
        loss_type=loss_type,
        n_batches=n_batches,
        dataset_mean=mean,
    )
    x = torch.randn(4, 6)

    with torch.no_grad():
        e_omitted = model.energy(x)
        e_none = model.energy(x, None)
        e_kw_none = model.energy(x, loss_type=None)
        e_explicit = model.energy(x, loss_type)

    assert e_omitted.shape == (4,)
    assert torch.isfinite(e_omitted).all()
    assert torch.equal(e_omitted, e_none)
    assert torch.equal(e_omitted, e_kw_none)
    assert torch.equal(e_omitted, e_explicit)


def test_cell_qvae_energy_bernoulli_without_dataset_mean_works() -> None:
    """Omitting loss_type works for Bernoulli CellQVAE even when dataset_mean is None."""
    model, _ = _build_cell_qvae(loss_type="bernoulli", dataset_mean=None)
    x = torch.rand(3, 6)
    with torch.no_grad():
        scores = model.energy(x)
    assert scores.shape == (3,)
    assert torch.isfinite(scores).all()


@pytest.mark.parametrize("configured", ["mse", "bernoulli"])
@pytest.mark.parametrize("bad_loss_type", ["other", "", 0, 123, True, False])
def test_cell_qvae_energy_rejects_mismatched_loss_type_before_encoding(
    configured: str,
    bad_loss_type,
) -> None:
    """Explicit mismatched or non-matching loss_type raises ValueError before encoding."""
    model, encoder = _build_cell_qvae(loss_type=configured)
    other_valid = "bernoulli" if configured == "mse" else "mse"

    for invalid in (other_valid, bad_loss_type):
        with pytest.raises(
            ValueError, match=r"loss_type must match model\.config\.loss_type"
        ):
            model.energy(torch.zeros(2, 6), loss_type=invalid)

    assert encoder.calls == 0


def test_cell_qvae_energy_with_real_qvae_encoder_matches_base_qvae() -> None:
    """Real QVAEEncoder-backed CellQVAE satisfies the polymorphic QVAE.energy(x) contract."""
    torch.manual_seed(0)
    input_dim = 6
    latent_dim = 4
    config = SimpleNamespace(
        num_latent_units=latent_dim,
        dist_beta=1.0,
        kl_beta=1.0,
        weight_decay=0.0,
        loss_type="bernoulli",
        sampler_type="sa",
    )
    model = CellQVAE(
        input_dimension=input_dim,
        activation_fct=nn.ReLU(),
        config=config,
        encoder=QVAEEncoder(input_dim=input_dim, hidden_dim=8, latent_dim=latent_dim),
        decoder=QVAEDecoder(latent_dim=latent_dim, hidden_dim=8, output_dim=input_dim),
        bm=BoltzmannMachine(num_nodes=latent_dim),
        sampler=object(),
        n_batches=0,
    )
    model.set_dataset_mean(torch.full((input_dim,), 0.25))
    model.eval()
    assert isinstance(model, QVAE)

    x = torch.rand(4, input_dim)
    with torch.no_grad():
        cell_energy = model.energy(x)
        base_energy = QVAE.energy(model, x)

    assert torch.equal(cell_energy, base_energy)


def test_cell_qvae_energy_rejects_unsupported_configured_loss_type() -> None:
    """Omitting loss_type still surfaces ValueError when config.loss_type is unsupported."""
    model, encoder = _build_cell_qvae(loss_type="unsupported")
    with pytest.raises(ValueError, match="Unsupported loss type: unsupported"):
        model.energy(torch.zeros(2, 6))
    assert encoder.calls == 0
