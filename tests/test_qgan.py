# -*- coding: utf-8 -*-
# Copyright (C) 2022-2026 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Unit and integration tests for the Quantum-Assisted GAN (QGAN) module."""

from __future__ import annotations

import importlib
import math

import numpy as np
import pytest
import torch
from torch import nn
import torch.nn.functional as F

import kaiwu as kw
from kaiwu.torch_plugin import (
    BoltzmannMachine,
    QGAN,
    QGANConfig,
    RestrictedBoltzmannMachine,
)
from kaiwu.torch_plugin.bm.gbrbm import GaussianBernoulliRestrictedBoltzmannMachine


class FixedPoolSampler:
    """Deterministic Ising sampler returning fixed spin pools."""

    def __init__(self, rows: np.ndarray) -> None:
        self._rows = np.asarray(rows, dtype=np.float32)
        self.calls = 0

    def solve(self, ising_mat: np.ndarray) -> np.ndarray:
        """Return the configured spin pool matching ``ising_mat`` width."""
        self.calls += 1
        assert self._rows.shape[1] == ising_mat.shape[0]
        return self._rows.copy()


class EmptySampler:
    """Sampler that returns an empty spin array to test error handling."""

    def solve(self, ising_mat: np.ndarray) -> np.ndarray:
        """Return an empty 2-D array of the expected width."""
        return np.empty((0, ising_mat.shape[0]), dtype=np.float32)


def _make_mlp(in_dim: int, out_dim: int, hidden: int = 8) -> nn.Sequential:
    """Build a small deterministic MLP for generator or discriminator tests."""
    return nn.Sequential(
        nn.Linear(in_dim, hidden),
        nn.LeakyReLU(0.2),
        nn.Linear(hidden, out_dim),
    )


class TestQGANExportsAndConfig:
    """Verify public exports, module aliases, checkpointing, and validation."""

    def test_public_exports_and_module_aliases(self) -> None:
        """QGAN and QGANConfig are exported at top-level and alias paths."""
        pkg = importlib.import_module("kaiwu.torch_plugin")
        assert "QGAN" in pkg.__all__
        assert "QGANConfig" in pkg.__all__

        flat_mod = importlib.import_module("kaiwu.torch_plugin.qgan")
        grouped_mod = importlib.import_module("kaiwu.torch_plugin.quantum_ai.qgan")
        assert flat_mod is grouped_mod
        assert flat_mod.QGAN is pkg.QGAN
        assert flat_mod.QGANConfig is pkg.QGANConfig
        assert pkg.QGAN.__module__ == "kaiwu.torch_plugin.qgan"
        assert pkg.QGANConfig.__module__ == "kaiwu.torch_plugin.qgan"

    def test_checkpoint_safe_globals_roundtrip(self, tmp_path) -> None:
        """QGAN class serializes under its public module path for safe loading."""
        qgan_cls = importlib.import_module("kaiwu.torch_plugin").QGAN
        ckpt = tmp_path / "qgan_cls.pt"
        torch.save(qgan_cls, ckpt)
        with torch.serialization.safe_globals([qgan_cls]):
            assert torch.load(ckpt, weights_only=True) is qgan_cls

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"loss_type": "lsgan"},
            {"prior_temperature": 0.0},
            {"prior_temperature": -1.0},
            {"prior_temperature": float("nan")},
            {"prior_temperature": float("inf")},
            {"gp_weight": -0.1},
            {"gp_weight": float("nan")},
            {"prior_weight_decay": -1e-4},
            {"prior_weight_decay": float("inf")},
            {"real_label": float("nan")},
            {"fake_label": float("inf")},
        ],
    )
    def test_invalid_config_rejected(self, kwargs) -> None:
        """QGANConfig validates loss type and numeric bounds eagerly."""
        with pytest.raises(ValueError):
            QGANConfig(**kwargs)

    def test_constructor_type_and_visible_only_validation(self) -> None:
        """QGAN validates component types and use_visible_only compatibility."""
        rbm = RestrictedBoltzmannMachine(2, 2, device="cpu")
        gen = _make_mlp(4, 3)
        disc = _make_mlp(3, 1)

        with pytest.raises(TypeError, match="AbstractBoltzmannMachine"):
            QGAN(prior=nn.Linear(4, 4), generator=gen, discriminator=disc)
        with pytest.raises(TypeError, match="generator"):
            QGAN(prior=rbm, generator=object(), discriminator=disc)
        with pytest.raises(TypeError, match="discriminator"):
            QGAN(prior=rbm, generator=gen, discriminator=object())

        bm = BoltzmannMachine(4, device="cpu")
        with pytest.raises(ValueError, match="num_visible"):
            QGAN(
                prior=bm,
                generator=_make_mlp(2, 3),
                discriminator=disc,
                config=QGANConfig(use_visible_only=True),
            )


class TestQGANPriorSamplingAndGeneration:
    """Verify prior sampling, batch sizing, visible slicing, and generation."""

    @pytest.mark.parametrize(
        "prior_factory, expected_full_dim",
        [
            (lambda: RestrictedBoltzmannMachine(2, 2, device="cpu"), 4),
            (lambda: BoltzmannMachine(4, device="cpu"), 4),
            (
                lambda: GaussianBernoulliRestrictedBoltzmannMachine(
                    2, 2, device=torch.device("cpu")
                ),
                4,
            ),
        ],
    )
    def test_sample_prior_supports_all_boltzmann_priors(
        self, prior_factory, expected_full_dim
    ) -> None:
        """QGAN samples seamlessly from RBM, full BM, and GBRBM priors."""
        prior = prior_factory()
        sampler = kw.classical.BruteForceOptimizer()
        qgan = QGAN(
            prior=prior,
            generator=_make_mlp(expected_full_dim, 3),
            discriminator=_make_mlp(3, 1),
            sampler=sampler,
        )
        samples = qgan.sample_prior(batch_size=5)
        assert samples.shape == (5, expected_full_dim)
        assert samples.device == qgan.device
        assert samples.dtype == qgan.dtype

    def test_sample_prior_accumulates_and_subsamples_reproducibly(self) -> None:
        """Batch sizing accumulates small pools and subsamples large pools."""
        rbm = RestrictedBoltzmannMachine(2, 2, device="cpu")
        pool = np.array(
            [
                [1, -1, 1, -1, 1],
                [-1, 1, -1, 1, 1],
                [1, 1, -1, -1, 1],
            ],
            dtype=np.float32,
        )
        sampler = FixedPoolSampler(pool)
        qgan = QGAN(
            prior=rbm,
            generator=_make_mlp(4, 2),
            discriminator=_make_mlp(2, 1),
            sampler=sampler,
        )

        raw = qgan.sample_prior()
        assert raw.shape == (3, 4)
        assert sampler.calls == 1

        accumulated = qgan.sample_prior(batch_size=7)
        assert accumulated.shape == (7, 4)
        assert sampler.calls == 4  # 1 + ceil(7/3)=3

        rng1 = torch.Generator().manual_seed(123)
        rng2 = torch.Generator().manual_seed(123)
        sub1 = qgan.sample_prior(batch_size=2, generator=rng1)
        sub2 = qgan.sample_prior(batch_size=2, generator=rng2)
        assert sub1.shape == (2, 4)
        torch.testing.assert_close(sub1, sub2)

    def test_sample_prior_error_cases(self) -> None:
        """Missing sampler, bad batch_size, and empty solver pools raise."""
        rbm = RestrictedBoltzmannMachine(2, 2, device="cpu")
        qgan_no_sampler = QGAN(
            prior=rbm,
            generator=_make_mlp(4, 2),
            discriminator=_make_mlp(2, 1),
            sampler=None,
        )
        with pytest.raises(ValueError, match="sampler"):
            qgan_no_sampler.sample_prior(batch_size=2)

        qgan_empty = QGAN(
            prior=rbm,
            generator=_make_mlp(4, 2),
            discriminator=_make_mlp(2, 1),
            sampler=EmptySampler(),
        )
        with pytest.raises(RuntimeError, match="empty"):
            qgan_empty.sample_prior(batch_size=2)

        for bad_batch in (0, -3, True):
            with pytest.raises(ValueError, match="batch_size"):
                qgan_empty.sample_prior(batch_size=bad_batch)

    def test_use_visible_only_and_generate_return_prior_states(self) -> None:
        """use_visible_only feeds visible spins to G while returning full states."""
        rbm = RestrictedBoltzmannMachine(2, 3, device="cpu")
        pool = np.array(
            [
                [1, -1, 1, -1, 1, 1],
                [-1, 1, -1, 1, -1, 1],
            ],
            dtype=np.float32,
        )
        qgan = QGAN(
            prior=rbm,
            generator=nn.Linear(2, 4),
            discriminator=nn.Linear(4, 1),
            sampler=FixedPoolSampler(pool),
            config=QGANConfig(use_visible_only=True),
        )
        generated, full_states = qgan.generate(
            num_samples=2, return_prior_states=True
        )
        assert full_states.shape == (2, 5)
        assert generated.shape == (2, 4)
        expected = qgan.forward(full_states)
        torch.testing.assert_close(generated, expected)


class TestQGANLossesAndGradients:
    """Verify BCE, WGAN-GP, Hinge, and Boltzmann prior loss math and gradients."""

    def _build_qgan(
        self, loss_type: str = "bce", **config_kwargs
    ) -> tuple[QGAN, torch.Tensor]:
        torch.manual_seed(7)
        rbm = RestrictedBoltzmannMachine(2, 2, device="cpu")
        pool = np.array(
            [
                [1, -1, 1, -1, 1],
                [-1, 1, -1, 1, 1],
                [1, 1, -1, -1, 1],
                [-1, -1, 1, 1, 1],
            ],
            dtype=np.float32,
        )
        cfg = QGANConfig(loss_type=loss_type, **config_kwargs)
        qgan = QGAN(
            prior=rbm,
            generator=_make_mlp(4, 3),
            discriminator=_make_mlp(3, 1),
            sampler=FixedPoolSampler(pool),
            config=cfg,
        )
        real = torch.randn(4, 3)
        return qgan, real

    def test_bce_losses_match_formula_and_isolate_gradients(self) -> None:
        """BCE D/G losses match BCEWithLogits and isolate D vs G gradients."""
        qgan, real = self._build_qgan("bce", real_label=0.9, fake_label=0.1)
        prior_states = qgan.sample_prior(batch_size=4)
        fake = qgan.forward(prior_states)

        d_loss = qgan.discriminator_loss(real, fake_data=fake)
        expected_d = F.binary_cross_entropy_with_logits(
            qgan.discriminator(real).reshape(-1),
            torch.full((4,), 0.9),
        ) + F.binary_cross_entropy_with_logits(
            qgan.discriminator(fake.detach()).reshape(-1),
            torch.full((4,), 0.1),
        )
        torch.testing.assert_close(d_loss, expected_d)

        qgan.zero_grad()
        d_loss.backward()
        assert any(
            p.grad is not None and p.grad.abs().sum() > 0
            for p in qgan.discriminator.parameters()
        )
        assert all(
            p.grad is None for p in qgan.generator.parameters()
        )
        assert all(p.grad is None for p in qgan.prior.parameters())

        qgan.zero_grad()
        g_loss = qgan.generator_loss(prior_states=prior_states)
        expected_g = F.binary_cross_entropy_with_logits(
            qgan.discriminator(qgan.forward(prior_states)).reshape(-1),
            torch.full((4,), 0.9),
        )
        torch.testing.assert_close(g_loss, expected_g)
        g_loss.backward()
        assert any(
            p.grad is not None and p.grad.abs().sum() > 0
            for p in qgan.generator.parameters()
        )
        assert all(p.grad is None for p in qgan.prior.parameters())

    def test_wgan_and_exact_gradient_penalty(self) -> None:
        """WGAN loss and gradient penalty match analytic values for linear D."""
        torch.manual_seed(0)
        rbm = RestrictedBoltzmannMachine(2, 2, device="cpu")
        linear_d = nn.Linear(3, 1, bias=False)
        with torch.no_grad():
            linear_d.weight.copy_(torch.tensor([[3.0, 4.0, 0.0]]))  # ||w|| = 5
        qgan = QGAN(
            prior=rbm,
            generator=nn.Linear(4, 3),
            discriminator=linear_d,
            sampler=kw.classical.BruteForceOptimizer(),
            config=QGANConfig(loss_type="wgan", gp_weight=10.0),
        )
        real = torch.randn(4, 3)
        fake = torch.randn(4, 3)

        gp = qgan.gradient_penalty(real, fake)
        # For linear D(x) = w^T x, ||grad|| = 5 everywhere -> (5 - 1)^2 = 16.
        torch.testing.assert_close(gp, torch.tensor(16.0), atol=1e-4, rtol=1e-4)

        d_loss = qgan.discriminator_loss(real, fake_data=fake)
        expected_d = (
            linear_d(fake).mean() - linear_d(real).mean() + 10.0 * torch.tensor(16.0)
        )
        torch.testing.assert_close(d_loss, expected_d, atol=1e-3, rtol=1e-3)

        g_loss = qgan.generator_loss(batch_size=4)
        assert torch.isfinite(g_loss)
        stats = qgan.get_last_stats()
        assert "gp" in stats and math.isclose(stats["gp"], 16.0, rel_tol=1e-3)

    def test_hinge_losses_match_formula(self) -> None:
        """Hinge discriminator and generator losses match their exact formulas."""
        qgan, real = self._build_qgan("hinge")
        states = qgan.sample_prior(batch_size=4)
        fake = qgan.forward(states)

        d_loss = qgan.discriminator_loss(real, fake_data=fake)
        expected_d = (
            F.relu(1.0 - qgan.discriminator(real).reshape(-1)).mean()
            + F.relu(1.0 + qgan.discriminator(fake.detach()).reshape(-1)).mean()
        )
        torch.testing.assert_close(d_loss, expected_d)

        g_loss = qgan.generator_loss(prior_states=states)
        expected_g = -qgan.discriminator(qgan.forward(states)).reshape(-1).mean()
        torch.testing.assert_close(g_loss, expected_g)

    def test_prior_loss_adversarial_weighting_and_explicit_positive_states(
        self,
    ) -> None:
        """Adversarial Boltzmann weighting and explicit positive states work."""
        qgan, _ = self._build_qgan(
            "bce", prior_temperature=0.5, prior_weight_decay=0.01
        )
        pos_states = torch.tensor(
            [[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0]]
        )
        neg_states = torch.tensor(
            [[0.0, 0.0, 1.0, 1.0], [1.0, 1.0, 0.0, 0.0]]
        )

        # 1. Explicit positive states mode
        explicit_loss = qgan.prior_loss(
            positive_states=pos_states, negative_states=neg_states
        )
        expected_wd = (
            0.01 * torch.sum(qgan.prior.quadratic_coef**2)
            + 0.01 * 0.5 * torch.sum(qgan.prior.linear_bias**2)
        )
        expected_explicit = qgan.prior.objective(pos_states, neg_states) + expected_wd
        torch.testing.assert_close(explicit_loss, expected_explicit)

        # 2. Adversarial importance-weighted mode
        qgan.zero_grad()
        adv_loss = qgan.prior_loss(
            prior_states=pos_states, negative_states=neg_states
        )
        with torch.no_grad():
            scores = qgan.discriminator(qgan.forward(pos_states)).reshape(-1)
            weights = torch.softmax((scores - scores.max()) / 0.5, dim=0)
        expected_adv = (
            torch.sum(weights * qgan.prior(pos_states))
            - qgan.prior(neg_states).mean()
            + expected_wd
        )
        torch.testing.assert_close(adv_loss, expected_adv)

        adv_loss.backward()
        assert any(
            p.grad is not None and p.grad.abs().sum() > 0
            for p in qgan.prior.parameters()
        )
        assert all(p.grad is None for p in qgan.generator.parameters())
        assert all(p.grad is None for p in qgan.discriminator.parameters())

        stats = qgan.get_last_stats()
        assert "prior_loss" in stats
        stats["prior_loss"] = -999.0
        assert qgan.get_last_stats()["prior_loss"] != -999.0

    def test_empty_real_data_and_mismatched_gp_shapes_rejected(self) -> None:
        """Empty batches, bad score shapes, and mismatched GP shapes raise."""
        qgan, _ = self._build_qgan("wgan", gp_weight=5.0)
        with pytest.raises(ValueError, match="non-empty"):
            qgan.discriminator_loss(torch.empty(0, 3))
        with pytest.raises(ValueError, match="non-empty"):
            qgan.gradient_penalty(torch.empty(0, 3), torch.empty(0, 3))
        with pytest.raises(ValueError, match="shape"):
            qgan.gradient_penalty(torch.randn(4, 3), torch.randn(3, 3))
        with pytest.raises(ValueError, match="non-empty"):
            qgan.generator_loss(prior_states=torch.empty(0, 4))
        with pytest.raises(ValueError, match="non-empty"):
            qgan.prior_loss(
                prior_states=torch.empty(0, 4),
                negative_states=torch.zeros(2, 4),
            )
        with pytest.raises(ValueError, match="non-empty"):
            qgan.prior_loss(
                positive_states=torch.zeros(2, 4),
                negative_states=torch.empty(0, 4),
            )

        bad_disc = QGAN(
            prior=RestrictedBoltzmannMachine(2, 2, device="cpu"),
            generator=nn.Linear(4, 3),
            discriminator=nn.Linear(3, 2),
            sampler=kw.classical.BruteForceOptimizer(),
        )
        with pytest.raises(ValueError, match="discriminator must return shape"):
            bad_disc.discriminator_loss(torch.randn(4, 3))

    def test_discriminator_loss_accepts_pre_sampled_prior_states(self) -> None:
        """discriminator_loss can generate fakes from caller-supplied prior states."""
        qgan, real = self._build_qgan("bce")
        states = qgan.sample_prior(batch_size=4)
        loss = qgan.discriminator_loss(real, prior_states=states)
        assert torch.isfinite(loss)
        stats = qgan.get_last_stats()
        assert "d_loss" in stats and "real_score_mean" in stats


class TestQGANEndToEndAndConversions:
    """End-to-end training with real Kaiwu optimizers, dtype moves, and checkpoints."""

    def test_end_to_end_training_with_brute_force_optimizer(self) -> None:
        """Full D, G, and Boltzmann prior updates run end to end with Kaiwu SDK."""
        torch.manual_seed(42)
        rbm = RestrictedBoltzmannMachine(2, 2, device="cpu")
        sampler = kw.classical.BruteForceOptimizer()
        qgan = QGAN(
            prior=rbm,
            generator=_make_mlp(4, 4),
            discriminator=_make_mlp(4, 1),
            sampler=sampler,
            config=QGANConfig(loss_type="bce", prior_weight_decay=1e-4),
            device="cpu",
            dtype=torch.float32,
        )

        opt_d = torch.optim.Adam(qgan.discriminator.parameters(), lr=1e-2)
        opt_g = torch.optim.Adam(qgan.generator.parameters(), lr=1e-2)
        opt_p = torch.optim.SGD(qgan.prior.parameters(), lr=1e-2)

        d_before = qgan.discriminator[0].weight.detach().clone()
        g_before = qgan.generator[0].weight.detach().clone()
        p_before = qgan.prior.quadratic_coef.detach().clone()

        real_batch = torch.randn(6, 4) + 1.0
        for _ in range(2):
            opt_d.zero_grad()
            d_loss = qgan.discriminator_loss(real_batch)
            d_loss.backward()
            opt_d.step()

            opt_g.zero_grad()
            g_loss = qgan.generator_loss(batch_size=6)
            g_loss.backward()
            opt_g.step()

            opt_p.zero_grad()
            p_loss = qgan.prior_loss(batch_size=6)
            p_loss.backward()
            opt_p.step()

            assert torch.isfinite(d_loss)
            assert torch.isfinite(g_loss)
            assert torch.isfinite(p_loss)

        assert not torch.equal(d_before, qgan.discriminator[0].weight)
        assert not torch.equal(g_before, qgan.generator[0].weight)
        assert not torch.equal(p_before, qgan.prior.quadratic_coef)

    @pytest.mark.kaiwu_license
    def test_end_to_end_training_with_simulated_annealing(self) -> None:
        """Full D, G, and prior updates also work with licensed Kaiwu SA."""
        torch.manual_seed(42)
        np.random.seed(42)
        rbm = RestrictedBoltzmannMachine(3, 3, device="cpu")
        sampler = kw.classical.SimulatedAnnealingOptimizer(
            initial_temperature=10.0,
            alpha=0.9,
            cutoff_temperature=0.1,
            iterations_per_t=5,
            size_limit=6,
        )
        qgan = QGAN(
            prior=rbm,
            generator=_make_mlp(6, 4),
            discriminator=_make_mlp(4, 1),
            sampler=sampler,
            config=QGANConfig(loss_type="bce"),
        )
        real_batch = torch.randn(6, 4)
        assert torch.isfinite(qgan.discriminator_loss(real_batch))
        assert torch.isfinite(qgan.generator_loss(batch_size=6))
        assert torch.isfinite(qgan.prior_loss(batch_size=6))

    def test_dtype_conversion_and_state_dict_roundtrip(self) -> None:
        """Moving QGAN to float64 keeps metadata, sampling, and checkpoints synced."""
        rbm = RestrictedBoltzmannMachine(2, 2, device="cpu")
        qgan = QGAN(
            prior=rbm,
            generator=nn.Linear(4, 2),
            discriminator=nn.Linear(2, 1),
            sampler=kw.classical.BruteForceOptimizer(),
        )
        qgan.double()
        assert qgan.dtype == torch.float64
        assert qgan.prior.quadratic_coef.dtype == torch.float64

        samples = qgan.sample_prior(batch_size=3)
        assert samples.dtype == torch.float64
        out = qgan.generate(num_samples=3)
        assert out.dtype == torch.float64

        # State dict round trip into a fresh float64 instance
        restored = QGAN(
            prior=RestrictedBoltzmannMachine(2, 2, device="cpu"),
            generator=nn.Linear(4, 2),
            discriminator=nn.Linear(2, 1),
            sampler=kw.classical.BruteForceOptimizer(),
        ).double()
        restored.load_state_dict(qgan.state_dict())
        torch.testing.assert_close(
            restored.prior.quadratic_coef, qgan.prior.quadratic_coef
        )
        torch.testing.assert_close(
            restored.generator.weight, qgan.generator.weight
        )
        torch.testing.assert_close(
            restored.discriminator.weight, qgan.discriminator.weight
        )

    def test_1d_discriminator_output_supported(self) -> None:
        """Discriminators returning shape (B,) work alongside (B, 1)."""

        class SqueezeDiscriminator(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.proj = nn.Linear(3, 1)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.proj(x).squeeze(-1)

        qgan = QGAN(
            prior=RestrictedBoltzmannMachine(2, 2, device="cpu"),
            generator=nn.Linear(4, 3),
            discriminator=SqueezeDiscriminator(),
            sampler=kw.classical.BruteForceOptimizer(),
        )
        d_loss = qgan.discriminator_loss(torch.randn(4, 3))
        g_loss = qgan.generator_loss(batch_size=4)
        p_loss = qgan.prior_loss(batch_size=4)
        assert torch.isfinite(d_loss)
        assert torch.isfinite(g_loss)
        assert torch.isfinite(p_loss)
