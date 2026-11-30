"""Offline checks for the fixed-budget Digits experiment."""

import runpy
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("sklearn")
experiment = runpy.run_path(str(
    Path(__file__).resolve().parents[1] / "example/feature_selection/pixel_stability.py"
))


def test_split_is_stratified_repeatable_and_disjoint():
    labels = np.repeat(np.arange(10), 20)
    train, test, fits = experiment["split_images"](labels, 42, 3)
    assert not set(train) & set(test)
    assert len(train) + len(test) == len(labels)
    assert len({tuple(sorted(fit)) for fit in fits}) == 3
    for fit, again in zip(fits, experiment["split_images"](labels, 42, 3)[2]):
        np.testing.assert_array_equal(fit, again)
        assert set(fit) <= set(train)
        np.testing.assert_array_equal(np.bincount(labels[fit]), np.full(10, 12))


def test_consensus_ties_and_pairwise_overlap():
    consensus, counts, overlap = experiment["summarize_masks"]([[2, 3], [1, 3], [0, 3]], 4, 2)
    np.testing.assert_array_equal(counts, [1, 1, 1, 3])
    np.testing.assert_array_equal(consensus, [0, 3])
    assert overlap == pytest.approx(1 / 3)


@pytest.mark.parametrize("budget,repeats", [(0, 2), (65, 2), (4, 1)])
def test_invalid_configuration(budget, repeats):
    with pytest.raises(ValueError, match="budget"):
        experiment["run"](budget, repeats)


def test_offline_pipeline():
    report = experiment["run"](16, 2, 17)
    assert report["train_images"] + report["test_images"] == 1797
    votes = np.asarray(report["pixel_vote_grid"])
    assert votes.shape == (8, 8)
    assert votes.sum() == 32
    for pixels in report["selected_per_fit"] + [report["consensus_pixels"]]:
        assert len(set(pixels)) == len(pixels) == 16
    scores = report["test_accuracy"]
    assert 0.5 < scores["consensus"] <= 1
    assert scores["random_mean"] == pytest.approx(np.mean(scores["random_runs"]))
