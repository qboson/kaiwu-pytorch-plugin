"""Regression tests for split-variable majority voting and conflict recovery on Kaiwu 1.4.x."""

from __future__ import annotations

import numpy as np
import pytest

import kaiwu as kw
from kaiwu.torch_plugin.aifs import qubo


def _build_split_plan(
    linear: np.ndarray,
    max_precision: int,
) -> tuple[qubo.PrecisionSplitExplorer, np.ndarray, qubo.PrecisionSplitPlan]:
    """Build a real Kaiwu precision-split plan from a 2-variable diagonal QUBO."""
    ising_pos = qubo.QuadraticLinearSolver().solve(np.zeros((2, 2), dtype=float), linear)
    explorer = qubo.PrecisionSplitExplorer(
        target_precision=2, max_bits=32, max_precision=max_precision
    )
    plan = explorer.search(qubo._to_kaiwu_ising_matrix(ising_pos))
    assert plan.split_size > ising_pos.shape[0]
    return explorer, ising_pos, plan


def test_restore_solution_vote_true_resolves_split_conflict_and_preserves_gauge() -> None:
    """vote=True resolves conflicting split copies via Z2-equivariant majority vote."""
    explorer, _, plan = _build_split_plan(np.array([-2.0, 14.0]), max_precision=5)
    # Block sizes are [1, 3, 3] for last_var_idx=[0, 3, 6].
    orig = np.array([1, -1, 1], dtype=int)
    consistent = kw.preprocess.construct_split_solution(orig, plan.last_var_idx).astype(int)

    # Flip one copy inside variable 1's 3-copy block (indices 1..3) -> 2-to-1 majority for -1.
    broken = consistent.copy()
    broken[1] *= -1

    restored = explorer.restore_solution(broken, vote=True)
    np.testing.assert_array_equal(restored, orig)

    # Global spin negation must negate the voted restoration identically (Z2 equivariance).
    restored_neg = explorer.restore_solution(-broken, vote=True)
    np.testing.assert_array_equal(restored_neg, -orig)


def test_restore_solution_vote_true_handles_even_copy_tie_with_valid_spins() -> None:
    """Exact 50/50 split-copy ties produce valid +-1 spins and preserve Z2 gauge symmetry."""
    explorer, _, plan = _build_split_plan(np.array([-2.0, 20.0]), max_precision=6)
    # Block sizes are [1, 4, 4] for last_var_idx=[0, 4, 8].
    block1_start = int(plan.last_var_idx[0]) + 1
    block1_stop = int(plan.last_var_idx[1]) + 1
    block1_size = block1_stop - block1_start
    assert block1_size == 4

    orig = np.array([1, -1, 1], dtype=int)
    tied = kw.preprocess.construct_split_solution(orig, plan.last_var_idx).astype(int)
    # Flip the second half of variable 1's 4 copies -> [-1, -1, +1, +1] exact 2-to-2 tie.
    tied[block1_start + block1_size // 2 : block1_stop] *= -1

    restored_pos = explorer.restore_solution(tied, vote=True)
    restored_neg = explorer.restore_solution(-tied, vote=True)

    assert np.all((restored_pos == -1) | (restored_pos == 1))
    np.testing.assert_array_equal(restored_pos, orig)
    np.testing.assert_array_equal(restored_neg, -restored_pos)


def test_restore_solution_vote_false_still_rejects_split_conflict() -> None:
    """Strict restoration (vote=False) continues to raise KaiwuError on conflicting copies."""
    explorer, _, plan = _build_split_plan(np.array([-2.0, 14.0]), max_precision=5)
    consistent = kw.preprocess.construct_split_solution(
        np.array([1, -1, 1], dtype=int), plan.last_var_idx
    ).astype(int)
    broken = consistent.copy()
    broken[1] *= -1

    with pytest.raises(kw.core.KaiwuError):
        explorer.restore_solution(broken, vote=False)


def test_solve_qubo_split_sa_recovers_from_conflicted_chains_under_vote_true_and_false(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """split_sa restores voted chains under vote=True and skips conflicted rows under vote=False."""
    quadratic = np.zeros((2, 2), dtype=float)
    linear = np.array([-2.0, 14.0], dtype=float)
    _, _, plan = _build_split_plan(linear, max_precision=5)

    # Optimal binary state is [1, 0] -> spins [+1, -1, +1]; suboptimal is [0, 1] -> [-1, +1, +1].
    opt_consistent = kw.preprocess.construct_split_solution(
        np.array([1, -1, 1], dtype=int), plan.last_var_idx
    ).astype(int)
    sub_consistent = kw.preprocess.construct_split_solution(
        np.array([-1, 1, 1], dtype=int), plan.last_var_idx
    ).astype(int)

    # Flip one copy of variable 1 (3-copy block at indices 1..3) -> 2-to-1 majority for -1.
    opt_broken = opt_consistent.copy()
    opt_broken[1] *= -1

    # Case 1: vote=True (default) resolves the single conflicted candidate via majority vote.
    monkeypatch.setattr(
        kw.classical.SimulatedAnnealingOptimizer,
        "solve",
        lambda self, matrix: opt_broken.reshape(1, -1),
    )
    voted = qubo.solve_qubo(
        quadratic,
        linear,
        np.array([0, 0], dtype=int),
        solver="split_sa",
        target_precision=2,
        max_precision=5,
        max_bits=32,
        vote=True,
    )
    np.testing.assert_array_equal(voted, np.array([1, 0], dtype=int))

    # Case 2: vote=False skips conflicted row 0 and selects lowest-energy valid row from the pool.
    monkeypatch.setattr(
        kw.classical.SimulatedAnnealingOptimizer,
        "solve",
        lambda self, matrix: np.vstack([opt_broken, sub_consistent, opt_consistent]),
    )
    strict = qubo.solve_qubo(
        quadratic,
        linear,
        np.array([0, 0], dtype=int),
        solver="split_sa",
        target_precision=2,
        max_precision=5,
        max_bits=32,
        vote=False,
        size_limit=3,
    )
    np.testing.assert_array_equal(strict, np.array([1, 0], dtype=int))

    # Case 3: vote=False with zero restorable candidates raises RuntimeError.
    monkeypatch.setattr(
        kw.classical.SimulatedAnnealingOptimizer,
        "solve",
        lambda self, matrix: opt_broken.reshape(1, -1),
    )
    with pytest.raises(RuntimeError, match="No feasible split solutions"):
        qubo.solve_qubo(
            quadratic,
            linear,
            np.array([0, 0], dtype=int),
            solver="split_sa",
            target_precision=2,
            max_precision=5,
            max_bits=32,
            vote=False,
        )


def test_restore_solution_preserves_legacy_three_arg_sdk_hook(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When restore_splitted_solution is present (Kaiwu 1.3.x), delegate directly with vote."""
    calls: list[tuple[np.ndarray, np.ndarray, bool]] = []

    def fake_restore_splitted(sol: np.ndarray, idx: np.ndarray, vote: bool) -> np.ndarray:
        calls.append((np.asarray(sol).copy(), np.asarray(idx).copy(), vote))
        return np.array([1, -1, 1], dtype=int)

    monkeypatch.setattr(
        kw.preprocess, "restore_splitted_solution", fake_restore_splitted, raising=False
    )
    result = qubo._restore_kaiwu_split_solution(
        np.array([1, -1, -1, -1, 1, 1, 1]),
        np.array([0, 3, 6]),
        vote=True,
    )
    np.testing.assert_array_equal(result, np.array([1, -1, 1], dtype=int))
    assert len(calls) == 1 and calls[0][2] is True
