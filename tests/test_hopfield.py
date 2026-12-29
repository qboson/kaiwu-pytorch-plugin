# -*- coding: utf-8 -*-
# Copyright (C) 2022-2026 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Unit and integration tests for IsingHopfieldNetwork."""

from __future__ import annotations

import importlib
import itertools

import numpy as np
import pytest
import torch

import kaiwu as kw
from kaiwu.torch_plugin import IsingHopfieldNetwork


class EmptySpinSampler:
    """Sampler returning an empty solution matrix to test error guards."""

    def solve(self, ising_mat: np.ndarray) -> np.ndarray:
        """Return empty 2-D spin array."""
        return np.empty((0, ising_mat.shape[0]), dtype=np.float32)


class TestHopfieldExportsAndValidation:
    """Verify exports, aliases, checkpoint allowlist, and argument validation."""

    def test_exports_aliases_and_checkpoint_allowlist(self, tmp_path) -> None:
        """IsingHopfieldNetwork exports under public and grouped module paths."""
        pkg = importlib.import_module("kaiwu.torch_plugin")
        assert "IsingHopfieldNetwork" in pkg.__all__

        flat_mod = importlib.import_module("kaiwu.torch_plugin.hopfield")
        grouped_mod = importlib.import_module("kaiwu.torch_plugin.bm.hopfield")
        assert flat_mod is grouped_mod
        assert flat_mod.IsingHopfieldNetwork is pkg.IsingHopfieldNetwork
        assert (
            pkg.IsingHopfieldNetwork.__module__ == "kaiwu.torch_plugin.hopfield"
        )

        ckpt = tmp_path / "hopfield_cls.pt"
        cls = pkg.IsingHopfieldNetwork
        torch.save(cls, ckpt)
        with torch.serialization.safe_globals([cls]):
            assert torch.load(ckpt, weights_only=True) is cls

    def test_invalid_constructor_and_store_args_rejected(self) -> None:
        """Bad neuron counts, parameter shapes, and invalid patterns raise."""
        for bad_n in (0, -2, True):
            with pytest.raises(ValueError, match="num_neurons"):
                IsingHopfieldNetwork(bad_n)

        with pytest.raises(ValueError, match="coupling"):
            IsingHopfieldNetwork(4, coupling=torch.zeros(3, 4))
        with pytest.raises(ValueError, match="bias"):
            IsingHopfieldNetwork(4, bias=torch.zeros(5))

        net = IsingHopfieldNetwork(4, device="cpu")
        with pytest.raises(ValueError, match="rule"):
            net.store_patterns(torch.ones(1, 4), rule="unknown")
        with pytest.raises(ValueError, match="\\{-1, \\+1\\}"):
            net.store_patterns(torch.tensor([[1.0, 0.0, -1.0, 1.0]]))
        with pytest.raises(ValueError, match="non-empty"):
            net.store_patterns(torch.empty(0, 4))
        with pytest.raises(ValueError, match="anchor_strength"):
            net.ising_matrix(torch.ones(4), anchor_strength=-0.5)
        with pytest.raises(ValueError, match="query is required"):
            net.ising_matrix(anchor_strength=1.0)


class TestHopfieldStorageAndIsingEquivalence:
    """Verify Hebbian/Storkey/Pseudoinverse storage and exact Ising compilation."""

    def test_all_storage_rules_produce_symmetric_zero_diag_fixed_points(self) -> None:
        """Orthogonal patterns are exact fixed points under all three storage rules."""
        patterns = torch.tensor(
            [
                [1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0],
                [1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0],
                [1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0],
            ],
            dtype=torch.float64,
        )
        for rule in ("hebbian", "storkey", "pseudoinverse"):
            net = IsingHopfieldNetwork(8, dtype=torch.float64, device="cpu")
            net.store_patterns(patterns, rule=rule)
            w = net.symmetrized_coupling()
            torch.testing.assert_close(w, w.t())
            torch.testing.assert_close(torch.diag(w), torch.zeros(8, dtype=torch.float64))

            relaxed = net.relax(patterns, num_steps=5, mode="sync")
            torch.testing.assert_close(relaxed, patterns)

    def test_pseudoinverse_stores_correlated_patterns_as_fixed_points(self) -> None:
        """Pseudoinverse rule accurately stabilizes correlated memory patterns."""
        patterns = torch.tensor(
            [
                [1.0, 1.0, 1.0, 1.0, 1.0, -1.0],
                [1.0, 1.0, 1.0, 1.0, -1.0, 1.0],
                [1.0, 1.0, 1.0, -1.0, 1.0, 1.0],
            ],
            dtype=torch.float64,
        )
        net = IsingHopfieldNetwork(6, dtype=torch.float64, device="cpu")
        net.store_patterns(patterns, rule="pseudoinverse")
        relaxed = net.relax(patterns, num_steps=5, mode="sync")
        torch.testing.assert_close(relaxed, patterns)

    def test_ising_matrix_exact_equivalence_free_and_clamped(self) -> None:
        """Ising Hamiltonian -z^T J z matches network energy on all 2^N states."""
        torch.manual_seed(0)
        net = IsingHopfieldNetwork(5, dtype=torch.float64, device="cpu")
        with torch.no_grad():
            net.coupling.copy_(torch.randn(5, 5, dtype=torch.float64) * 0.5)
            net.bias.copy_(torch.randn(5, dtype=torch.float64) * 0.4)
        query = torch.tensor([1.0, -1.0, 1.0, -1.0, 1.0], dtype=torch.float64)
        alpha = 0.7

        # 1. Free Ising matrix (all 2^5 = 32 states)
        ising_free = net.ising_matrix(query=query, anchor_strength=alpha)
        assert ising_free.shape == (6, 6)
        np.testing.assert_allclose(ising_free, ising_free.T, atol=1e-12)
        np.testing.assert_allclose(np.diag(ising_free), 0.0, atol=1e-12)

        all_spins = torch.tensor(
            list(itertools.product([-1.0, 1.0], repeat=5)), dtype=torch.float64
        )
        e_true = net.energy(all_spins, query=query, anchor_strength=alpha).detach().numpy()
        z_plus = np.concatenate([all_spins.numpy(), np.ones((32, 1))], axis=1)
        z_minus = -z_plus
        e_plus = -np.einsum("bi,ij,bj->b", z_plus, ising_free, z_plus)
        e_minus = -np.einsum("bi,ij,bj->b", z_minus, ising_free, z_minus)
        np.testing.assert_allclose(e_plus, e_minus, atol=1e-12)
        np.testing.assert_allclose(e_true, e_plus, atol=1e-11)

        # 2. Clamped submatrix (first 2 spins clamped, last 3 free -> 8 states)
        mask = torch.tensor([True, True, False, False, False])
        ising_clamped = net.ising_matrix(
            query=query, anchor_strength=alpha, mask=mask
        )
        assert ising_clamped.shape == (4, 4)
        np.testing.assert_allclose(ising_clamped, ising_clamped.T, atol=1e-12)
        np.testing.assert_allclose(np.diag(ising_clamped), 0.0, atol=1e-12)

        free_spins = torch.tensor(
            list(itertools.product([-1.0, 1.0], repeat=3)), dtype=torch.float64
        )
        clamped_prefix = query[:2].unsqueeze(0).expand(8, -1)
        full_sub = torch.cat([clamped_prefix, free_spins], dim=-1)
        e_sub_true = (
            net.energy(full_sub, query=query, anchor_strength=alpha).detach().numpy()
        )
        z_sub = np.concatenate([free_spins.numpy(), np.ones((8, 1))], axis=1)
        e_sub_ising = -np.einsum("bi,ij,bj->b", z_sub, ising_clamped, z_sub)
        diff = e_sub_true - e_sub_ising
        assert float(np.max(diff) - np.min(diff)) < 1e-11


class TestHopfieldRetrievalRelaxAndTraining:
    """Verify Kaiwu SDK retrieval, clamped completion, relaxation, and SGD training."""

    def test_sdk_brute_force_retrieval_and_clamped_completion(self) -> None:
        """Kaiwu BruteForceOptimizer accurately retrieves corrupted and masked memories."""
        p0 = torch.tensor([1.0, 1.0, 1.0, -1.0, -1.0, -1.0])
        p1 = torch.tensor([1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
        patterns = torch.stack([p0, p1], dim=0)

        net = IsingHopfieldNetwork(6, device="cpu")
        net.store_patterns(patterns, rule="hebbian")
        sampler = kw.classical.BruteForceOptimizer()

        # Corrupted queries (1 bit flipped) anchored weakly to break +/- spin symmetry
        corrupted = torch.stack(
            [
                torch.tensor([-1.0, 1.0, 1.0, -1.0, -1.0, -1.0]),
                torch.tensor([1.0, -1.0, -1.0, -1.0, 1.0, -1.0]),
            ],
            dim=0,
        )
        retrieved = net.retrieve(corrupted, sampler, anchor_strength=0.4)
        torch.testing.assert_close(retrieved, patterns)

        overlaps = net.pattern_overlap(retrieved, patterns)
        torch.testing.assert_close(torch.diag(overlaps), torch.ones(2))

        # Clamped completion: fix first 3 spins of p0, reconstruct last 3 spins
        mask = torch.tensor([True, True, True, False, False, False])
        masked_query = torch.tensor([[1.0, 1.0, 1.0, 1.0, 1.0, 1.0]])
        completed = net.retrieve(masked_query, sampler, mask=mask)
        torch.testing.assert_close(completed[0], p0)

        # All-clamped mask returns query unchanged without calling solver
        all_clamped = net.retrieve(
            masked_query, EmptySpinSampler(), mask=torch.ones(6, dtype=torch.bool)
        )
        torch.testing.assert_close(all_clamped, masked_query)

    def test_async_relax_decreases_energy_and_reproduces_with_generator(self) -> None:
        """Asynchronous relaxation monotonically lowers energy and respects RNG."""
        torch.manual_seed(5)
        net = IsingHopfieldNetwork(8, device="cpu")
        with torch.no_grad():
            net.coupling.copy_(torch.randn(8, 8) * 0.4)
            net.bias.copy_(torch.randn(8) * 0.2)

        queries = torch.sign(torch.randn(4, 8))
        queries[queries == 0] = 1.0
        e_before = net.energy(queries)

        rng1 = torch.Generator().manual_seed(17)
        rng2 = torch.Generator().manual_seed(17)
        r1 = net.relax(queries, num_steps=10, mode="async", generator=rng1)
        r2 = net.relax(queries, num_steps=10, mode="async", generator=rng2)
        torch.testing.assert_close(r1, r2)
        assert bool(torch.all(net.energy(r1) <= e_before + 1e-5))

        with pytest.raises(ValueError, match="mode"):
            net.relax(queries, mode="invalid")
        with pytest.raises(ValueError, match="num_steps"):
            net.relax(queries, num_steps=0)

    def test_contrastive_training_step_and_empty_solver_guard(self) -> None:
        """Contrastive objective updates coupling/bias; empty solver output raises."""
        net = IsingHopfieldNetwork(4, device="cpu")
        pos = torch.tensor([[1.0, 1.0, -1.0, -1.0], [-1.0, 1.0, -1.0, 1.0]])
        neg = torch.tensor([[-1.0, -1.0, -1.0, -1.0], [1.0, 1.0, 1.0, 1.0]])

        opt = torch.optim.SGD(net.parameters(), lr=0.1)
        w_before = net.coupling.detach().clone()
        b_before = net.bias.detach().clone()
        loss = net.objective(pos, neg)
        loss.backward()
        opt.step()
        assert torch.isfinite(loss)
        assert not torch.equal(w_before, net.coupling)
        assert not torch.equal(b_before, net.bias)

        with pytest.raises(RuntimeError, match="spin rows"):
            net.retrieve(pos[:1], EmptySpinSampler())

        net.double()
        assert net.dtype == torch.float64
        assert net.ising_matrix().dtype == np.float64
