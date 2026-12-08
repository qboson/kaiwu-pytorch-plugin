"""Regression tests for sequence normalization in DPLM comparison metrics."""

import importlib.util
from pathlib import Path
import sys
import types

import pytest

_UTILS_DIR = (
    Path(__file__).resolve().parents[1]
    / "example"
    / "qdiffusion"
    / "dplm"
    / "utils"
)


def _load_metrics_module():
    package = types.ModuleType("_dplm_utils_norm_test")
    package.__path__ = [str(_UTILS_DIR)]
    sys.modules[package.__name__] = package
    spec = importlib.util.spec_from_file_location(
        f"{package.__name__}.metrics", _UTILS_DIR / "metrics.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_compare_generation_sets_normalizes_whitespace_to_match_quality_summary() -> None:
    metrics = _load_metrics_module()
    ref = [("p1", "A C D E"), ("p2", "  F G H I  ")]
    baseline = [("p1", "ACDE"), ("p2", "FGHI")]
    guided = [("p1", "A C D E"), ("p2", "F G H X")]

    q_base = metrics.evaluate_generation_quality(ref, baseline, label="baseline")
    q_guided = metrics.evaluate_generation_quality(ref, guided, label="guided")
    cmp = metrics.compare_generation_sets(ref, baseline, guided)

    assert cmp["changed_sequences"] == 1
    assert cmp["changed_fraction"] == pytest.approx(0.5)
    assert cmp["baseline_identity_mean"] == pytest.approx(
        q_base.identity_to_reference_mean
    )
    assert cmp["baseline_identity_mean"] == pytest.approx(1.0)
    assert cmp["guided_identity_mean"] == pytest.approx(
        q_guided.identity_to_reference_mean
    )
    assert cmp["guided_identity_mean"] == pytest.approx(0.875)


def test_compare_generation_sets_treats_spaced_and_compact_as_unchanged() -> None:
    metrics = _load_metrics_module()
    ref = [("p1", "M A K L")]
    baseline = [("p1", "MAKL")]
    guided = [("p1", " M A K L ")]

    cmp = metrics.compare_generation_sets(ref, baseline, guided)

    assert cmp["changed_sequences"] == 0
    assert cmp["changed_fraction"] == 0.0
    assert cmp["baseline_identity_mean"] == pytest.approx(1.0)
    assert cmp["guided_identity_mean"] == pytest.approx(1.0)


def test_compare_generation_sets_preserves_compact_sequence_metrics() -> None:
    metrics = _load_metrics_module()
    ref = [("p1", "ACDE")]
    baseline = [("p1", "ACDE")]
    guided = [("p1", "ACDF")]

    cmp = metrics.compare_generation_sets(ref, baseline, guided)

    assert cmp["changed_sequences"] == 1
    assert cmp["changed_fraction"] == pytest.approx(1.0)
    assert cmp["baseline_identity_mean"] == pytest.approx(1.0)
    assert cmp["guided_identity_mean"] == pytest.approx(0.75)
