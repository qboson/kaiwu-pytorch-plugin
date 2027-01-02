# -*- coding: utf-8 -*-
"""
Unit tests for kpp usage statistics module.

Test focus:
1. kpp_caller_context context manager (set/restore, nesting, exception safety)
2. Global switch (env var / code API / priority / disabled skip)
"""
# pylint: disable=protected-access,import-outside-toplevel

import os
import sys
import threading
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))


def _get_us():
    """Always import and return the live usage_stats module."""
    import kaiwu.torch_plugin.usage_stats
    return sys.modules['kaiwu.torch_plugin.usage_stats']


class TestKppCallerContext(unittest.TestCase):
    """Test the kpp_caller_context context manager."""

    def test_context_manager_does_not_raise(self):
        """Context manager executes without error (even if kaiwu SDK unavailable)."""
        us = _get_us()
        with us.kpp_caller_context():
            pass  # Should not raise

    def test_context_manager_restores_on_exception(self):
        """Context manager restores state even when block raises."""
        us = _get_us()
        ctx = us._kpp_caller_context
        initial = getattr(ctx, "source", None) if ctx else None

        with self.assertRaises(RuntimeError):
            with us.kpp_caller_context():
                raise RuntimeError("test")

        final = getattr(ctx, "source", None) if ctx else None
        self.assertEqual(initial, final)

    def test_nested_context_does_not_corrupt(self):
        """Nested calls preserve outer context."""
        us = _get_us()
        ctx = us._kpp_caller_context
        if ctx is None:
            self.skipTest("kaiwu SDK not available")

        ctx.source = None
        with us.kpp_caller_context("outer"):
            self.assertEqual(ctx.source, "outer")
            with us.kpp_caller_context("inner"):
                self.assertEqual(ctx.source, "inner")
            self.assertEqual(ctx.source, "outer")
        self.assertIsNone(ctx.source)

    def test_custom_source_applied(self):
        """Custom source value is set and restored."""
        us = _get_us()
        ctx = us._kpp_caller_context
        if ctx is None:
            self.skipTest("kaiwu SDK not available")

        ctx.source = None
        with us.kpp_caller_context("myframework"):
            self.assertEqual(ctx.source, "myframework")
        self.assertIsNone(ctx.source)

    def test_noop_when_disabled(self):
        """When disabled, context manager does not modify source."""
        us = _get_us()
        ctx = us._kpp_caller_context

        us.disable_usage_stats()
        try:
            if ctx is not None:
                ctx.source = None
            with us.kpp_caller_context():
                if ctx is not None:
                    self.assertIsNone(ctx.source)
        finally:
            us.enable_usage_stats()

    def test_restores_absent_source_attribute(self):
        """Exiting kpp_caller_context removes source when it was initially absent."""
        us = _get_us()
        local_ctx = threading.local()
        with mock.patch.object(us, "_kpp_caller_context", local_ctx), \
                mock.patch.object(us, "_STATS_ENABLED", True):
            self.assertFalse(hasattr(local_ctx, "source"))
            with us.kpp_caller_context():
                self.assertEqual(local_ctx.source, "kpp")
            self.assertFalse(hasattr(local_ctx, "source"))

    def test_restores_absent_source_on_exception(self):
        """Absent source attribute is restored even when the wrapped block raises."""
        us = _get_us()
        local_ctx = threading.local()
        with mock.patch.object(us, "_kpp_caller_context", local_ctx), \
                mock.patch.object(us, "_STATS_ENABLED", True):
            self.assertFalse(hasattr(local_ctx, "source"))
            with self.assertRaises(RuntimeError):
                with us.kpp_caller_context("custom"):
                    self.assertEqual(local_ctx.source, "custom")
                    raise RuntimeError("boom")
            self.assertFalse(hasattr(local_ctx, "source"))

    def test_preserves_explicit_none_source(self):
        """An explicitly set source=None is preserved instead of deleted."""
        us = _get_us()
        local_ctx = threading.local()
        local_ctx.source = None
        with mock.patch.object(us, "_kpp_caller_context", local_ctx), \
                mock.patch.object(us, "_STATS_ENABLED", True):
            with us.kpp_caller_context():
                self.assertEqual(local_ctx.source, "kpp")
            self.assertTrue(hasattr(local_ctx, "source"))
            self.assertIsNone(local_ctx.source)

    def test_nested_contexts_restore_absent_outer_source(self):
        """Nested contexts restore inner -> outer -> absent cleanly."""
        us = _get_us()
        local_ctx = threading.local()
        with mock.patch.object(us, "_kpp_caller_context", local_ctx), \
                mock.patch.object(us, "_STATS_ENABLED", True):
            self.assertFalse(hasattr(local_ctx, "source"))
            with us.kpp_caller_context("outer"):
                self.assertEqual(local_ctx.source, "outer")
                with us.kpp_caller_context("inner"):
                    self.assertEqual(local_ctx.source, "inner")
                self.assertEqual(local_ctx.source, "outer")
            self.assertFalse(hasattr(local_ctx, "source"))

    def test_restores_absent_source_when_deleted_inside_block(self):
        """Deleting source inside the block does not raise AttributeError on exit."""
        us = _get_us()
        local_ctx = threading.local()
        with mock.patch.object(us, "_kpp_caller_context", local_ctx), \
                mock.patch.object(us, "_STATS_ENABLED", True):
            with us.kpp_caller_context():
                del local_ctx.source
            self.assertFalse(hasattr(local_ctx, "source"))

    def test_worker_thread_restores_absent_source_independently(self):
        """Worker thread restores absence without affecting main thread state."""
        us = _get_us()
        local_ctx = threading.local()
        local_ctx.source = "main"
        worker_errors = []

        def worker():
            try:
                self.assertFalse(hasattr(local_ctx, "source"))
                with us.kpp_caller_context("worker"):
                    self.assertEqual(local_ctx.source, "worker")
                self.assertFalse(hasattr(local_ctx, "source"))
            except AssertionError as exc:
                worker_errors.append(exc)

        with mock.patch.object(us, "_kpp_caller_context", local_ctx), \
                mock.patch.object(us, "_STATS_ENABLED", True):
            thread = threading.Thread(target=worker)
            thread.start()
            thread.join()

        self.assertEqual(worker_errors, [])
        self.assertEqual(local_ctx.source, "main")

    def test_disabled_does_not_create_absent_source(self):
        """Disabled stats leaves an absent source attribute untouched."""
        us = _get_us()
        local_ctx = threading.local()
        with mock.patch.object(us, "_kpp_caller_context", local_ctx), \
                mock.patch.object(us, "_STATS_ENABLED", False):
            with us.kpp_caller_context():
                self.assertFalse(hasattr(local_ctx, "source"))
            self.assertFalse(hasattr(local_ctx, "source"))


class TestStatsSwitch(unittest.TestCase):
    """Test the global statistics switch."""

    def setUp(self):
        """Reset switch state before each test."""
        us = _get_us()
        us._STATS_ENABLED = None
        us._ENV_STATS_CACHE = None

    def tearDown(self):
        """Reset after each test to avoid pollution."""
        us = _get_us()
        us._STATS_ENABLED = None
        us._ENV_STATS_CACHE = None
        os.environ.pop("KPP_STATS_ENABLED", None)

    def test_default_enabled(self):
        """Stats are enabled by default."""
        us = _get_us()
        self.assertTrue(us.is_usage_stats_enabled())

    def test_env_var_disable(self):
        """Stats can be disabled via KPP_STATS_ENABLED env var."""
        us = _get_us()
        os.environ["KPP_STATS_ENABLED"] = "false"
        self.assertFalse(us.is_usage_stats_enabled())

    def test_code_disable(self):
        """Stats can be disabled via code API."""
        us = _get_us()
        us.disable_usage_stats()
        self.assertFalse(us.is_usage_stats_enabled())

    def test_code_enable(self):
        """Stats can be re-enabled via code API."""
        us = _get_us()
        us.disable_usage_stats()
        self.assertFalse(us.is_usage_stats_enabled())
        us.enable_usage_stats()
        self.assertTrue(us.is_usage_stats_enabled())

    def test_code_overrides_env(self):
        """Code-level setting takes precedence over env var."""
        us = _get_us()
        os.environ["KPP_STATS_ENABLED"] = "false"
        us.enable_usage_stats()
        self.assertTrue(us.is_usage_stats_enabled())

    def test_env_var_true_values(self):
        """Various truthy env var values are accepted."""
        for val in ("true", "1", "yes", "on"):
            os.environ["KPP_STATS_ENABLED"] = val
            us = _get_us()
            us._ENV_STATS_CACHE = None
            self.assertTrue(us.is_usage_stats_enabled(), f"Failed for value: {val}")

    def test_env_var_false_values(self):
        """Non-truthy env var values disable stats."""
        for val in ("false", "0", "no", "off", "anything"):
            os.environ["KPP_STATS_ENABLED"] = val
            us = _get_us()
            us._ENV_STATS_CACHE = None
            self.assertFalse(us.is_usage_stats_enabled(), f"Failed for value: {val}")


if __name__ == "__main__":
    unittest.main()
