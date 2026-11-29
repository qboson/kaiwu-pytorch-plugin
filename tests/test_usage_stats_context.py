"""Test local caller attribution without an optional SDK context hook."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, local

import pytest

from kaiwu.torch_plugin import usage_stats


@pytest.fixture
def caller_context(monkeypatch):
    """Provide a thread-local context without sending SDK usage data."""
    context = local()
    monkeypatch.setattr(usage_stats, "_kpp_caller_context", context)
    monkeypatch.setattr(usage_stats, "_STATS_ENABLED", True)
    return context


def test_nested_context_restores_source_after_exception(caller_context):
    caller_context.source = "original"

    with usage_stats.kpp_caller_context("outer"):
        assert caller_context.source == "outer"
        with pytest.raises(RuntimeError, match="sample failed"):
            with usage_stats.kpp_caller_context("inner"):
                assert caller_context.source == "inner"
                raise RuntimeError("sample failed")
        assert caller_context.source == "outer"

    assert caller_context.source == "original"


def test_disabled_context_preserves_source(caller_context, monkeypatch):
    monkeypatch.setattr(usage_stats, "_STATS_ENABLED", False)
    caller_context.source = "original"

    with usage_stats.kpp_caller_context("ignored"):
        assert caller_context.source == "original"

    assert caller_context.source == "original"


def test_simultaneous_callers_keep_separate_sources(caller_context):
    barrier = Barrier(2)

    def run_sample(original, source):
        caller_context.source = original
        with usage_stats.kpp_caller_context(source):
            barrier.wait(timeout=10)
            observed = caller_context.source
            barrier.wait(timeout=10)
        return observed, caller_context.source

    with ThreadPoolExecutor(max_workers=2) as pool:
        left = pool.submit(run_sample, "left-original", "left-call")
        right = pool.submit(run_sample, "right-original", "right-call")
        assert left.result() == ("left-call", "left-original")
        assert right.result() == ("right-call", "right-original")