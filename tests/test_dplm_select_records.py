"""Regression tests for max_records boundary handling in DPLM select_records."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import types

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
DPLM_DIR = REPO_ROOT / "example" / "qdiffusion" / "dplm"
SIMPLE_TRAIN_PATH = (
    REPO_ROOT / "example" / "qdiffusion" / "simple" / "simple_train_example.py"
)


def _load_module(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _load_workflow_helpers() -> types.ModuleType:
    pkg_root = "_kpp_test_dplm_select"
    pkg_names = (
        (pkg_root, DPLM_DIR),
        (f"{pkg_root}.utils", DPLM_DIR / "utils"),
        (f"{pkg_root}.workflows", DPLM_DIR / "workflows"),
    )
    submodules = (
        (f"{pkg_root}.utils.io", DPLM_DIR / "utils" / "io.py"),
        (f"{pkg_root}.utils.metrics", DPLM_DIR / "utils" / "metrics.py"),
        (f"{pkg_root}.utils.runtime", DPLM_DIR / "utils" / "runtime.py"),
        (
            f"{pkg_root}.workflows.workflow_helpers",
            DPLM_DIR / "workflows" / "workflow_helpers.py",
        ),
    )
    created = [name for name, _ in pkg_names] + [name for name, _ in submodules]
    saved = {name: sys.modules.get(name) for name in created}
    try:
        for name, directory in pkg_names:
            pkg = types.ModuleType(name)
            pkg.__path__ = [str(directory)]
            sys.modules[name] = pkg
        loaded: types.ModuleType | None = None
        for name, path in submodules:
            loaded = _load_module(name, path)
        assert loaded is not None
        return loaded
    finally:
        for name, previous in saved.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous


def _load_simple_train_example() -> types.ModuleType:
    mod_name = "_kpp_test_simple_train_select"
    stub_names = (
        mod_name,
        "_example_bootstrap",
        "dplm",
        "dplm.utils",
        "dplm.utils.dplm_builder",
    )
    saved_modules = {name: sys.modules.get(name) for name in stub_names}
    saved_path = list(sys.path)
    try:
        bootstrap = types.ModuleType("_example_bootstrap")
        bootstrap.ensure_repo_src_on_path = lambda: None
        sys.modules["_example_bootstrap"] = bootstrap

        for name in ("dplm", "dplm.utils", "dplm.utils.dplm_builder"):
            sys.modules[name] = types.ModuleType(name)
        sys.modules["dplm.utils.dplm_builder"].build_qdiffusion = None

        return _load_module(mod_name, SIMPLE_TRAIN_PATH)
    finally:
        sys.path[:] = saved_path
        for name, previous in saved_modules.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous


WORKFLOW_HELPERS = _load_workflow_helpers()
SIMPLE_TRAIN_EXAMPLE = _load_simple_train_example()

SAMPLE_RECORDS = [
    ("short", "AC"),
    ("seq1", "ACDEFG"),
    ("seq2", "GHIKLMN"),
    ("long", "ACDEFGHIKLMNPQRSTVWY"),
    ("seq3", "PQRST"),
]


@pytest.mark.parametrize(
    "select_fn",
    [WORKFLOW_HELPERS.select_records, SIMPLE_TRAIN_EXAMPLE.select_records],
    ids=["workflow_helpers", "simple_train_example"],
)
def test_select_records_zero_limit_returns_empty(select_fn):
    """max_records=0 must return an empty list even when valid records exist."""
    result = select_fn(
        SAMPLE_RECORDS,
        min_length=4,
        max_length=10,
        max_records=0,
    )
    assert result == []


@pytest.mark.parametrize(
    "select_fn",
    [WORKFLOW_HELPERS.select_records, SIMPLE_TRAIN_EXAMPLE.select_records],
    ids=["workflow_helpers", "simple_train_example"],
)
@pytest.mark.parametrize("bad_limit", [-1, -5])
def test_select_records_negative_limit_raises(select_fn, bad_limit):
    """Negative max_records must raise ValueError instead of returning records."""
    with pytest.raises(ValueError, match="non-negative"):
        select_fn(
            SAMPLE_RECORDS,
            min_length=4,
            max_length=10,
            max_records=bad_limit,
        )


@pytest.mark.parametrize(
    "select_fn",
    [WORKFLOW_HELPERS.select_records, SIMPLE_TRAIN_EXAMPLE.select_records],
    ids=["workflow_helpers", "simple_train_example"],
)
def test_select_records_positive_limits_preserve_filtering(select_fn):
    """Positive max_records preserves length filtering and prefix truncation."""
    assert select_fn(
        SAMPLE_RECORDS,
        min_length=4,
        max_length=10,
        max_records=1,
    ) == [("seq1", "ACDEFG")]

    assert select_fn(
        SAMPLE_RECORDS,
        min_length=4,
        max_length=10,
        max_records=2,
    ) == [("seq1", "ACDEFG"), ("seq2", "GHIKLMN")]


def test_workflow_helpers_select_records_none_limit_keeps_all_valid():
    """workflow_helpers.select_records(max_records=None) keeps all in-range records."""
    result = WORKFLOW_HELPERS.select_records(
        SAMPLE_RECORDS,
        min_length=4,
        max_length=10,
        max_records=None,
    )
    assert result == [
        ("seq1", "ACDEFG"),
        ("seq2", "GHIKLMN"),
        ("seq3", "PQRST"),
    ]
