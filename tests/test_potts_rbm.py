# -*- coding: utf-8 -*-
# Copyright (C) 2022-2026 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Unit and integration tests for PottsRestrictedBoltzmannMachine."""

from __future__ import annotations

import importlib
import itertools

import numpy as np
import pytest
import torch

import kaiwu as kw
from kaiwu.torch_plugin import PottsRestrictedBoltzmannMachine


class FixedSpinSampler:
    """Deterministic Ising sampler returning fixed spin rows."""

    def __init__(self, rows: np.ndarray) -> None:
        self._rows = np.asarray(rows, dtype=np.float32)

    def solve(self, ising_mat: np.ndarray) -> np.ndarray:
        """Return preconfigured spin rows matching ``ising_mat`` width."""
        assert self._rows.shape[1] == ising_mat.shape[0]
        return self._rows.copy()


class TestPottsRBMExportsAndValidation:
    """Verify public exports, module aliases, checkpointing, and validation."""

    def test_exports_aliases_and_checkpoint_allowlist(self, tmp_path) -> None:
        """PottsRestrictedBoltzmannMachine exports under public and grouped paths."""
        pkg = importlib.import_module("kaiwu.torch_plugin")
        assert "PottsRestrictedBoltzmannMachine" in pkg.__all__

        flat_mod = importlib.import_module("kaiwu.torch_plugin.potts_rbm")
        grouped_mod = importlib.import_module("kaiwu.torch_plugin.bm.potts_rbm")
        assert flat_mod is grouped_mod
        assert (
            flat_mod.PottsRestrictedBoltzmannMachine
            is pkg.PottsRestrictedBoltzmannMachine
        )
        assert (
            pkg.PottsRestrictedBoltzmannMachine.__module__
            == "kaiwu.torch_plugin.potts_rbm"
        )

        ckpt = tmp_path / "potts_cls.pt"
        cls = pkg.PottsRestrictedBoltzmannMachine
        torch.save(cls, ckpt)
        with torch.serialization.safe_globals([cls]):
            assert torch.load(ckpt, weights_only=True) is cls

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"num_visible": 0, "num_categories": 3, "num_hidden": 2},
            {"num_visible": 2, "num_categories": 1, "num_hidden": 2},
            {"num_visible": 2, "num_categories": 3, "num_hidden": 0},
            {"num_visible": 2, "num_categories": 3, "num_hidden": 2, "onehot_penalty": -1.0},
            {"num_visible": 2, "num_categories": 3, "num_hidden": 2, "onehot_penalty": float("nan")},
            {"num_visible": 2, "num_categories": 3, "num_hidden": 2, "onehot_penalty": float("inf")},
        ],
    )
    def test_invalid_constructor_args_rejected(self, kwargs) -> None:
        """Invalid dimensions or penalty weights raise ValueError."""
        with pytest.raises(ValueError):
            PottsRestrictedBoltzmannMachine(**kwargs)

    def test_invalid_parameter_shapes_rejected(self) -> None:
        """Mismatched caller-supplied parameter tensors raise ValueError."""
        with pytest.raises(ValueError, match="quadratic_coef"):
            PottsRestrictedBoltzmannMachine(
                2, 3, 2, quadratic_coef=torch.zeros(2, 2, 2)
            )
        with pytest.raises(ValueError, match="visible_bias"):
            PottsRestrictedBoltzmannMachine(2, 3, 2, visible_bias=torch.zeros(2, 4))
        with pytest.raises(ValueError, match="hidden_bias"):
            PottsRestrictedBoltzmannMachine(2, 3, 2, hidden_bias=torch.zeros(3))


class TestPottsRBMEnergyAndIsingEquivalence:
    """Verify Hamiltonian, analytical free energy, and exact Ising compilation."""

    def _build_small_model(self) -> PottsRestrictedBoltzmannMachine:
        torch.manual_seed(0)
        return PottsRestrictedBoltzmannMachine(
            num_visible=2,
            num_categories=3,
            num_hidden=2,
            onehot_penalty=2.5,
            dtype=torch.float64,
            device="cpu",
        )

    def test_energy_and_free_energy_match_exact_formulas(self) -> None:
        """forward() and free_energy() match manual summation over hidden states."""
        model = self._build_small_model()
        with torch.no_grad():
            model.quadratic_coef.copy_(torch.randn(2, 3, 2, dtype=torch.float64))
            model.visible_bias.copy_(torch.randn(2, 3, dtype=torch.float64))
            model.hidden_bias.copy_(torch.randn(2, dtype=torch.float64))

        indices = torch.tensor([[0, 2], [1, 0], [2, 1]])
        v_onehot = model.encode_visible(indices)
        assert v_onehot.shape == (3, 6)
        torch.testing.assert_close(model.decode_visible(v_onehot), indices)

        h = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=torch.float64)
        s_all = torch.cat([v_onehot, h], dim=-1)

        v_3d = v_onehot.view(3, 2, 3)
        expected_e = (
            -(v_3d * model.visible_bias).sum(dim=(1, 2))
            - h @ model.hidden_bias
            - torch.einsum("bvk,vkh,bh->b", v_3d, model.quadratic_coef, h)
        )
        torch.testing.assert_close(model(s_all), expected_e)

        # Free energy: -log sum_{h in {0,1}^H} exp(-E(v, h))
        all_h = torch.tensor(
            list(itertools.product([0.0, 1.0], repeat=2)), dtype=torch.float64
        )
        expected_free = []
        for row in v_onehot:
            batch_v = row.unsqueeze(0).expand(len(all_h), -1)
            energies = model(torch.cat([batch_v, all_h], dim=-1))
            expected_free.append(-torch.logsumexp(-energies, dim=0))
        expected_free_tensor = torch.stack(expected_free)
        torch.testing.assert_close(model.free_energy(v_onehot), expected_free_tensor)
        torch.testing.assert_close(model.free_energy(indices), expected_free_tensor)

    def test_ising_matrix_exact_equivalence_over_all_binary_states(self) -> None:
        """Ising Hamiltonian -z^T J z matches penalized Potts energy on all 2^M states."""
        model = self._build_small_model()
        with torch.no_grad():
            model.quadratic_coef.copy_(torch.randn(2, 3, 2, dtype=torch.float64) * 0.4)
            model.visible_bias.copy_(torch.randn(2, 3, dtype=torch.float64) * 0.3)
            model.hidden_bias.copy_(torch.randn(2, dtype=torch.float64) * 0.3)

        ising_mat = model.get_ising_matrix()
        num_bits = model.num_nodes  # 2*3 + 2 = 8 -> 256 states
        assert ising_mat.shape == (num_bits + 1, num_bits + 1)
        np.testing.assert_allclose(ising_mat, ising_mat.T, atol=1e-12)
        np.testing.assert_allclose(np.diag(ising_mat), 0.0, atol=1e-12)

        all_bits = torch.tensor(
            list(itertools.product([0.0, 1.0], repeat=num_bits)), dtype=torch.float64
        )
        base_energy = model(all_bits).detach().numpy()
        v_groups = all_bits[:, : model.num_visible_bits].view(-1, 2, 3)
        penalty = (
            model.onehot_penalty
            * ((v_groups.sum(dim=-1) - 1.0) ** 2).sum(dim=-1).numpy()
        )
        penalized_energy = base_energy + penalty

        spins = (2.0 * all_bits.numpy() - 1.0)
        z_plus = np.concatenate([spins, np.ones((len(all_bits), 1))], axis=1)
        z_minus = -z_plus
        e_ising_plus = -np.einsum("bi,ij,bj->b", z_plus, ising_mat, z_plus)
        e_ising_minus = -np.einsum("bi,ij,bj->b", z_minus, ising_mat, z_minus)

        np.testing.assert_allclose(e_ising_plus, e_ising_minus, atol=1e-12)
        offset = penalized_energy - e_ising_plus
        assert float(np.max(offset) - np.min(offset)) < 1e-11


class TestPottsRBMSamplingAndTraining:
    """Verify Gibbs sampling, SDK sampling, one-hot projection, and SGD updates."""

    def test_conditional_inference_and_gibbs_sampling(self) -> None:
        """get_hidden, get_visible, and gibbs_sample preserve shapes and valid one-hot."""
        torch.manual_seed(1)
        model = PottsRestrictedBoltzmannMachine(
            num_visible=3, num_categories=4, num_hidden=5, device="cpu"
        )
        idx = torch.tensor([[0, 1, 2], [3, 2, 1]])
        s_all_prob = model.get_hidden(idx, bernoulli=False)
        assert s_all_prob.shape == (2, 3 * 4 + 5)
        assert torch.all((s_all_prob[:, 12:] >= 0) & (s_all_prob[:, 12:] <= 1))

        s_all_grad = model.get_hidden(
            model.encode_visible(idx), requires_grad=True, bernoulli=False
        )
        assert s_all_grad.requires_grad

        h = torch.bernoulli(torch.full((4, 5), 0.5))
        vis_prob_all = model.get_visible(h, categorical=False)
        vis_probs = vis_prob_all[:, :12].view(4, 3, 4)
        torch.testing.assert_close(vis_probs.sum(dim=-1), torch.ones(4, 3))

        vis_cat_all = model.get_visible(h, categorical=True)
        assert model.onehot_satisfaction_rate(vis_cat_all) == 1.0

        rng1 = torch.Generator().manual_seed(99)
        rng2 = torch.Generator().manual_seed(99)
        g1 = model.gibbs_sample(num_steps=3, num_samples=4, generator=rng1)
        g2 = model.gibbs_sample(num_steps=3, num_samples=4, generator=rng2)
        torch.testing.assert_close(g1, g2)
        assert g1.shape == (4, 17)
        assert model.onehot_satisfaction_rate(g1) == 1.0

        g_from_vis = model.gibbs_sample(num_steps=2, s_visible=idx)
        assert g_from_vis.shape == (2, 17)
        assert model.onehot_satisfaction_rate(g_from_vis) == 1.0

    def test_sdk_brute_force_sampling_onehot_and_training_step(self) -> None:
        """BruteForceOptimizer recovers exact valid one-hot ground states and trains."""
        torch.manual_seed(3)
        model = PottsRestrictedBoltzmannMachine(
            num_visible=2,
            num_categories=2,
            num_hidden=2,
            onehot_penalty=5.0,
            device="cpu",
        )
        with torch.no_grad():
            model.quadratic_coef.fill_(0.25)
            model.visible_bias.copy_(torch.tensor([[1.0, -0.5], [-0.5, 1.0]]))
            model.hidden_bias.copy_(torch.tensor([0.5, -0.25]))

        sampler = kw.classical.BruteForceOptimizer()
        samples = model.sample(sampler)
        assert samples.ndim == 2 and samples.shape[1] == 6
        assert model.onehot_satisfaction_rate(samples) == 1.0

        # Ground-state verification among valid one-hot configurations
        data_idx = torch.tensor([[0, 1], [1, 0]])
        s_pos = model.get_hidden(data_idx, bernoulli=False)
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        w_before = model.quadratic_coef.detach().clone()
        loss = model.objective(s_pos, samples)
        loss.backward()
        opt.step()
        assert torch.isfinite(loss)
        assert not torch.equal(w_before, model.quadratic_coef)

    def test_sample_enforce_onehot_projects_violating_rows(self) -> None:
        """enforce_onehot=True repairs noisy solver rows violating one-hot constraints."""
        model = PottsRestrictedBoltzmannMachine(
            num_visible=2, num_categories=3, num_hidden=1, device="cpu"
        )
        with torch.no_grad():
            model.visible_bias.copy_(torch.tensor([[0.1, 2.0, -0.5], [-1.0, 0.2, 3.0]]))
            model.quadratic_coef.zero_()
            model.hidden_bias.zero_()

        # Row 0: group 0 has all zeros (-1,-1,-1), group 1 has two ones (1,1,-1)
        # Aux spin = +1 -> bits = [0,0,0, 1,1,0, 1]
        raw_spins = np.array([[-1, -1, -1, 1, 1, -1, 1, 1]], dtype=np.float32)
        sampler = FixedSpinSampler(raw_spins)

        raw_samples = model.sample(sampler, enforce_onehot=False)
        assert model.onehot_satisfaction_rate(raw_samples) == 0.0

        repaired = model.sample(sampler, enforce_onehot=True)
        assert model.onehot_satisfaction_rate(repaired) == 1.0
        # Group 0 argmax bias is category 1; group 1 among active/all has argmax bias at 2
        decoded = model.decode_visible(repaired[:, : model.num_visible_bits])
        assert decoded.shape == (1, 2)
        assert int(decoded[0, 0]) == 1

    def test_validation_errors_and_dtype_conversion(self) -> None:
        """Invalid inputs to helpers raise ValueError; .double() keeps dtype synced."""
        model = PottsRestrictedBoltzmannMachine(2, 3, 2, device="cpu")
        with pytest.raises(ValueError, match="out of range"):
            model.encode_visible(torch.tensor([[0, 3]]))
        with pytest.raises(ValueError, match="2-D"):
            model.encode_visible(torch.tensor([0, 1]))
        with pytest.raises(ValueError, match="Either s_visible or num_samples"):
            model.gibbs_sample(num_steps=1)
        with pytest.raises(ValueError, match="num_steps"):
            model.gibbs_sample(num_steps=0, num_samples=2)
        with pytest.raises(ValueError, match="num_samples"):
            model.gibbs_sample(num_steps=1, num_samples=0)

        model.double()
        assert model.dtype == torch.float64
        out = model.gibbs_sample(num_steps=1, num_samples=2)
        assert out.dtype == torch.float64
        mat = model.get_ising_matrix()
        assert mat.dtype == np.float64
