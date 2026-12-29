"""CPU checks for the AIFS stability example, without a remote solver."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch


def load_example():
    """Import only the example, without adding its directory to sys.path."""
    root = Path(__file__).resolve().parents[1]
    script = root / "example/feature_selection/selection_stability.py"
    spec = importlib.util.spec_from_file_location("selection_stability", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("seed", [1, 31])
def test_signal_coverage_and_refit(seed):
    """Repeated probes can swap without losing the independent signal."""
    demo = load_example()
    train = demo.readings(256, seed)
    calibration = demo.readings(64, seed + 1)
    results = demo.select(train, calibration, repeats=16, seed=seed + 3)
    for pairs in results.values():
        assert len(pairs) == 16
        assert all(0 <= a < b < 4 for a, b in pairs)

    test = demo.readings(512, seed + 2)
    coverage, mse = demo.summarize(results["AIFS"], train, test)
    baseline, baseline_mse = demo.summarize(results["Correlation"], train, test)
    assert coverage >= 14
    assert coverage > baseline
    assert mse < baseline_mse


def test_bootstrap_is_reproducible_without_resetting_global_rng():
    """Identical local seeds give the same pairs and leave PyTorch RNG alone."""
    demo = load_example()
    state = torch.random.get_rng_state()
    data = demo.readings(256, 1), demo.readings(64, 2)
    first = demo.select(*data, repeats=8)
    assert demo.select(*data, repeats=8) == first
    assert torch.equal(torch.random.get_rng_state(), state)


def test_weighted_error_and_group_coverage():
    """Two room columns do not cover two signals. Repeated pairs count twice."""
    demo = load_example()
    train = demo.readings(256, 37)
    test = demo.readings(64, 38)
    pairs = [(0, 1), (0, 2), (0, 2)]
    coverage, mse = demo.summarize(pairs, train, test)
    assert coverage == 2
    # Independently refit by least squares on an augmented design matrix.
    expected = []
    for columns in pairs:
        design = train[0][:, columns].numpy()
        penalty = np.sqrt(0.02 * len(design)) * np.eye(2)
        weights = np.linalg.lstsq(
            np.vstack((design, penalty)), np.r_[train[1].numpy(), 0., 0.], rcond=None,
        )[0]
        expected.append(np.mean((test[0][:, columns].numpy() @ weights - test[1].numpy()) ** 2))
    assert mse == pytest.approx(np.mean(expected), abs=1e-12, rel=0)


def test_calibration_check_replays_identical_draws():
    """Only calibration is sliced. Generating a fresh four-row dataset would change it."""
    demo = load_example()
    training = demo.readings(256, 91)
    inputs, target = demo.readings(64, 92)
    test = demo.readings(512, 94)
    results = list(demo.calibration_check(seed=91, repeats=5))
    assert [row[0] for row in results] == [64, 4]
    for size, matches, coverage, mse in results:
        data = inputs[:size], target[:size]
        pairs = demo.select(training, data, repeats=5, seed=93)
        assert matches == sum(a == b for a, b in zip(pairs["AIFS"], pairs["Six-pair check"]))
        assert (coverage, mse) == pytest.approx(demo.summarize(pairs["AIFS"], training, test))


def test_pair_check_uses_frozen_weights():
    """The reference must score masked predictions before any refit."""
    demo = load_example()
    training = demo.readings(256, 47)
    calibration = demo.readings(64, 48)
    _, reference = demo.calibrate(training, calibration)
    weights = demo.fit(*training)
    inputs, target = calibration
    scores = {}
    for first in range(4):
        for second in range(first + 1, 4):
            mask = torch.zeros_like(weights)
            mask[[first, second]] = 1
            scores[first, second] = torch.mean(((inputs * mask) @ weights - target) ** 2)
    assert reference == min(scores, key=scores.get)


def test_calibration_uses_every_row_for_both_methods():
    """An informative tail beyond the default 1,000-row derivative limit counts."""
    demo = load_example()
    basis = torch.eye(4, dtype=torch.float64)
    training = basis, basis.sum(dim=1)
    prefix = basis[:2].repeat(500, 1)
    tail = 2 * basis[2:].repeat(500, 1)
    # Equal fitted weights and disjoint signals make the top two columns exact.
    for inputs in (torch.cat((prefix, tail)), torch.cat((tail, prefix))):
        pair, reference = demo.calibrate(training, (inputs, inputs.sum(dim=1)))
        assert reference == (2, 3)
        assert pair == reference
