"""Feature-count projection scores bit flips by delta; results must match brute force.

The projection helper used to re-evaluate the full O(d^2) QUBO objective for
every candidate feature flip at each step (O(k * d^3) for k adjustments).
It now maintains field = H @ x + l and updates deltas in O(d) per step
(O(d^2 + k * d) total). On integer matrices the arithmetic is exact, so the
greedy trajectory -- including smallest-index tie-breaking -- must be
identical to the brute-force reference below.
"""

import numpy as np
import pytest
from torch import nn

from kaiwu.torch_plugin.aifs import FeatureSelectionWrapper


def _brute_force_project(
    candidate_mask: np.ndarray,
    quadratic_matrix: np.ndarray,
    linear_vector: np.ndarray,
    min_selected: int,
    max_selected: int,
    explicit_min: bool,
) -> np.ndarray:
    projected = np.asarray(candidate_mask, dtype=int).copy()

    def objective_after_change(index: int, value: int) -> float:
        changed = projected.copy()
        changed[index] = value
        return float(
            0.5 * changed @ quadratic_matrix @ changed + linear_vector @ changed
        )

    selected_count = int(projected.sum())
    while selected_count > max_selected:
        selected_indices = np.flatnonzero(projected)
        drop_index = min(
            selected_indices,
            key=lambda index: (objective_after_change(int(index), 0), int(index)),
        )
        projected[int(drop_index)] = 0
        selected_count -= 1

    enforce_minimum = explicit_min or selected_count == 0
    while enforce_minimum and selected_count < min_selected:
        unselected_indices = np.flatnonzero(projected == 0)
        add_index = min(
            unselected_indices,
            key=lambda index: (objective_after_change(int(index), 1), int(index)),
        )
        projected[int(add_index)] = 1
        selected_count += 1

    return projected


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("size", [1, 2, 5, 17, 40])
def test_delta_projection_drop_matches_brute_force(seed, size):
    rng = np.random.default_rng(seed)
    quadratic = rng.integers(-5, 6, size=(size, size)).astype(float)
    quadratic = 0.5 * (quadratic + quadratic.T)
    linear = rng.integers(-5, 6, size=size).astype(float)
    candidate = np.ones(size, dtype=int)
    max_selected = max(0, size // 3)

    selector = FeatureSelectionWrapper(
        nn.Identity(),
        feature_dim=size,
        min_selected_features=0,
        max_selected_features=max_selected,
    )
    actual = selector._project_selected_feature_count(candidate, quadratic, linear)
    expected = _brute_force_project(
        candidate, quadratic, linear, 0, max_selected, explicit_min=True
    )
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("size", [1, 2, 5, 17, 40])
def test_delta_projection_add_matches_brute_force(seed, size):
    rng = np.random.default_rng(100 + seed)
    quadratic = rng.integers(-5, 6, size=(size, size)).astype(float)
    quadratic = 0.5 * (quadratic + quadratic.T)
    linear = rng.integers(-5, 6, size=size).astype(float)
    candidate = np.zeros(size, dtype=int)
    min_selected = max(1, (2 * size) // 3)

    selector = FeatureSelectionWrapper(
        nn.Identity(),
        feature_dim=size,
        min_selected_features=min_selected,
        max_selected_features=size,
    )
    actual = selector._project_selected_feature_count(candidate, quadratic, linear)
    expected = _brute_force_project(
        candidate, quadratic, linear, min_selected, size, explicit_min=True
    )
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("seed", range(4))
def test_delta_projection_handles_asymmetric_quadratic_matrix(seed):
    rng = np.random.default_rng(200 + seed)
    size = 18
    quadratic = rng.integers(-5, 6, size=(size, size)).astype(float)
    linear = rng.integers(-5, 6, size=size).astype(float)
    candidate = rng.integers(0, 2, size=size)

    for min_sel, max_sel in [(0, 4), (12, size)]:
        selector = FeatureSelectionWrapper(
            nn.Identity(),
            feature_dim=size,
            min_selected_features=min_sel,
            max_selected_features=max_sel,
        )
        actual = selector._project_selected_feature_count(candidate, quadratic, linear)
        expected = _brute_force_project(
            candidate, quadratic, linear, min_sel, max_sel, explicit_min=True
        )
        np.testing.assert_array_equal(actual, expected)


def test_delta_projection_preserves_smallest_index_tie_breaking():
    size = 6
    quadratic = np.ones((size, size), dtype=float)
    linear = np.zeros(size, dtype=float)

    # All flips have identical deltas; smallest indices must be chosen first.
    drop_selector = FeatureSelectionWrapper(
        nn.Identity(),
        feature_dim=size,
        min_selected_features=0,
        max_selected_features=2,
    )
    dropped = drop_selector._project_selected_feature_count(
        np.ones(size, dtype=int), quadratic, linear
    )
    np.testing.assert_array_equal(dropped, np.array([0, 0, 0, 0, 1, 1]))

    add_selector = FeatureSelectionWrapper(
        nn.Identity(),
        feature_dim=size,
        min_selected_features=3,
        max_selected_features=size,
    )
    added = add_selector._project_selected_feature_count(
        np.zeros(size, dtype=int), quadratic, linear
    )
    np.testing.assert_array_equal(added, np.array([1, 1, 1, 0, 0, 0]))


def test_delta_projection_respects_implicit_minimum_and_does_not_mutate_inputs():
    size = 10
    quadratic = np.eye(size, dtype=float)
    linear = np.arange(size, dtype=float)
    linear_copy = linear.copy()
    candidate = np.array([0, 0, 1, 0, 0, 0, 0, 0, 0, 0], dtype=int)

    # Implicit min_selected_features = ceil(0.2 * 10) = 2, but non-empty mask
    # must stay unchanged when min_selected_features was not explicitly passed.
    selector = FeatureSelectionWrapper(nn.Identity(), feature_dim=size)
    projected = selector._project_selected_feature_count(candidate, quadratic, linear)
    np.testing.assert_array_equal(projected, candidate)
    np.testing.assert_array_equal(linear, linear_copy)

    # Empty mask still recovers to the implicit minimum.
    recovered = selector._project_selected_feature_count(
        np.zeros(size, dtype=int), quadratic, linear
    )
    assert int(recovered.sum()) == selector.min_selected_features
    np.testing.assert_array_equal(recovered, np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0]))


def test_delta_projection_large_dimension_matches_brute_force_and_preserves_validation():
    rng = np.random.default_rng(42)
    size = 64
    quadratic = rng.normal(size=(size, size))
    quadratic = 0.5 * (quadratic + quadratic.T)
    linear = rng.normal(size=size)
    candidate = np.ones(size, dtype=int)

    selector = FeatureSelectionWrapper(
        nn.Identity(),
        feature_dim=size,
        min_selected_features=0,
        max_selected_features=12,
    )
    actual = selector._project_selected_feature_count(candidate, quadratic, linear)
    expected = _brute_force_project(
        candidate, quadratic, linear, 0, 12, explicit_min=True
    )
    np.testing.assert_array_equal(actual, expected)

    with pytest.raises(ValueError, match="candidate_mask must have shape"):
        selector._project_selected_feature_count(np.ones(size - 1), quadratic, linear)
    with pytest.raises(ValueError, match="binary 0/1"):
        selector._project_selected_feature_count(
            np.full(size, 2, dtype=int), quadratic, linear
        )
