"""A flat feature-selection objective must stay flat after precision adjustment."""

import itertools

import kaiwu
import numpy as np
import pytest

from kaiwu.torch_plugin.optimization import qubo


@pytest.mark.parametrize("dtype", [np.int32, np.float32, np.float64])
@pytest.mark.parametrize("precision", [4, 8, 14])
def test_zero_adjustment_preserves_coefficients_and_has_finite_metadata(dtype, precision):
    """Zero needs one signed bit and unit scaling, without aliasing the input."""
    original = np.zeros((3, 3), dtype=dtype)
    adjusted, metadata = qubo.PrecisionSplitExplorer._adjust_to_precision(original, precision)
    np.testing.assert_array_equal(adjusted, np.zeros((3, 3), dtype=int))
    assert np.issubdtype(adjusted.dtype, np.integer)
    assert metadata == {"precision": 1, "multiplier": 1.0}
    assert not np.shares_memory(adjusted, original)
    adjusted[0, 1] = 1
    np.testing.assert_array_equal(original, np.zeros((3, 3)))


@pytest.mark.parametrize("precision", [4, 8, 14])
def test_zero_search_uses_real_split_and_restores_all_original_spin_vectors(precision):
    """Public precision search retains a flat energy landscape at every source width."""
    explorer = qubo.PrecisionSplitExplorer(
        target_precision=precision, max_bits=16, max_precision=precision + 4
    )
    plan = explorer.search(np.zeros((3, 3)))
    assert plan.source_precision == precision + 4
    assert plan.split_size == 3
    assert plan.precision_info == {"precision": 1, "multiplier": 1.0}
    np.testing.assert_array_equal(plan.adjusted_matrix, np.zeros((3, 3)))
    np.testing.assert_array_equal(plan.split_matrix, np.zeros((3, 3)))
    np.testing.assert_array_equal(plan.last_var_idx, np.arange(3))
    for spins in itertools.product((-1, 1), repeat=3):
        spins = np.asarray(spins)
        np.testing.assert_array_equal(explorer.restore_solution(spins), spins)
        assert spins @ plan.split_matrix @ spins == 0


def test_small_nonzero_couplings_still_use_sdk_scaling(monkeypatch):
    # A tolerance-based zero check would erase this valid contribution.
    original = np.array([[0, 2.0 ** -32], [2.0 ** -32, 0]])
    metadata = {"precision": 2, "multiplier": 2.0 ** 32}

    def bit_width(matrix, precision):
        np.testing.assert_array_equal(matrix, original)
        assert precision == 8
        return metadata

    monkeypatch.setattr(qubo, "_get_kaiwu_precision_helpers", lambda: (None, bit_width))
    adjusted, info = qubo.PrecisionSplitExplorer._adjust_to_precision(original, 8)
    np.testing.assert_array_equal(adjusted, [[0, 1], [1, 0]])
    assert info == metadata


def test_zero_qubo_reaches_offline_optimizer_and_decodes_spins(monkeypatch, tmp_path):
    """Exercise the public solver, stubbing only the hardware optimizer."""
    calls = []

    class OfflineCIM:
        def __init__(self, **kwargs):
            pass

        def solve(self, matrix):
            calls.append(matrix.copy())
            return np.array([[-1, 1, -1]])

    monkeypatch.setattr(kaiwu.common.CheckpointManager, "save_dir", None)
    monkeypatch.setattr(kaiwu.cim, "CIMOptimizer", OfflineCIM)
    selected = qubo.solve_qubo(
        np.zeros((2, 2)), np.zeros(2), np.ones(2, dtype=int),
        solver="kaiwu_cim", save_dir=tmp_path, cleanup_records=False,
    )
    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0], np.zeros((3, 3)))
    np.testing.assert_array_equal(selected, [1, 0])
