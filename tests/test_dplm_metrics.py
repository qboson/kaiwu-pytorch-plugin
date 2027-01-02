"""Regression tests for DPLM sequence-quality JSD edge cases."""

import importlib.util
import math
import sys
import types
from pathlib import Path

import pytest

UTILS_DIR = (
    Path(__file__).resolve().parents[1] / "example/qdiffusion/dplm/utils"
)


def _load_metrics_module():
    """Load dplm/utils/metrics.py without importing optional training deps."""
    pkg_name = "_dplm_metrics_test_pkg"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(UTILS_DIR)]
        sys.modules[pkg_name] = pkg

        io_spec = importlib.util.spec_from_file_location(
            f"{pkg_name}.io", UTILS_DIR / "io.py"
        )
        io_mod = importlib.util.module_from_spec(io_spec)
        sys.modules[f"{pkg_name}.io"] = io_mod
        io_spec.loader.exec_module(io_mod)

        metrics_spec = importlib.util.spec_from_file_location(
            f"{pkg_name}.metrics", UTILS_DIR / "metrics.py"
        )
        metrics_mod = importlib.util.module_from_spec(metrics_spec)
        sys.modules[f"{pkg_name}.metrics"] = metrics_mod
        metrics_spec.loader.exec_module(metrics_mod)
    return sys.modules[f"{pkg_name}.metrics"]


METRICS = _load_metrics_module()


class TestJsdFromCounts:
    """Verify Jensen-Shannon divergence handling for empty and non-empty counts."""

    def test_both_empty_returns_zero(self):
        assert METRICS.jsd_from_counts({}, {}) == pytest.approx(0.0)
        assert METRICS.jsd_from_counts({"A": 0}, {"B": 0}) == pytest.approx(0.0)

    def test_reference_empty_candidate_nonempty_returns_log2(self):
        assert METRICS.jsd_from_counts({}, {"ABC": 1}) == pytest.approx(
            math.log(2.0)
        )
        assert METRICS.jsd_from_counts({"A": 0}, {"A": 5}) == pytest.approx(
            math.log(2.0)
        )

    def test_candidate_empty_reference_nonempty_returns_log2(self):
        assert METRICS.jsd_from_counts({"ABC": 3}, {}) == pytest.approx(
            math.log(2.0)
        )
        assert METRICS.jsd_from_counts({"A": 5}, {"A": 0}) == pytest.approx(
            math.log(2.0)
        )

    def test_short_reference_kmer_vs_nonempty_candidate_returns_log2(self):
        ref_kmers = METRICS.kmer_distribution(["AB", "AB"], 3)
        cand_kmers = METRICS.kmer_distribution(["ABC", "ABC"], 3)
        assert ref_kmers == {}
        assert cand_kmers == {"ABC": 2}
        assert METRICS.jsd_from_counts(ref_kmers, cand_kmers) == pytest.approx(
            math.log(2.0)
        )

    def test_evaluate_generation_quality_flags_empty_generations(self):
        summary = METRICS.evaluate_generation_quality(
            reference_records=[("ref_0", "ACDEF")],
            generated_records=[("gen_0", "")],
            label="empty_gen",
        )
        assert summary.amino_acid_jsd == pytest.approx(math.log(2.0))
        assert summary.kmer2_jsd == pytest.approx(math.log(2.0))
        assert summary.kmer3_jsd == pytest.approx(math.log(2.0))

    def test_nondegenerate_distributions_preserve_exact_jsd(self):
        # Identical distributions have JSD == 0.
        assert METRICS.jsd_from_counts(
            {"A": 2, "B": 6}, {"A": 1, "B": 3}
        ) == pytest.approx(0.0)
        # Disjoint non-empty distributions have maximal JSD == ln(2).
        assert METRICS.jsd_from_counts({"A": 4}, {"B": 4}) == pytest.approx(
            math.log(2.0)
        )
        # Symmetry and closed-form check: P=(1,0), Q=(0.5,0.5), M=(0.75,0.25).
        expected = 0.5 * (1.0 * math.log(1.0 / 0.75)) + 0.5 * (
            0.5 * math.log(0.5 / 0.75) + 0.5 * math.log(0.5 / 0.25)
        )
        assert METRICS.jsd_from_counts(
            {"A": 2}, {"A": 1, "B": 1}
        ) == pytest.approx(expected)
        assert METRICS.jsd_from_counts(
            {"A": 1, "B": 1}, {"A": 2}
        ) == pytest.approx(expected)
