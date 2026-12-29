"""Regression tests for _kaiwu_compat.normalize_task_mode across SDK versions and types."""

from enum import Enum
import inspect

import numpy as np
import pytest

import kaiwu as kw
from kaiwu.torch_plugin import _kaiwu_compat as compat
from kaiwu.torch_plugin.aifs import qubo


class _StringModeEnum(Enum):
    OPT = "optimization"
    QUOTA = " QUOTA "
    SAMPLE = "sample"
    SAMPLING = "\tSampling\n"
    UNKNOWN = "anneal"


class _StrSubclassModeEnum(str, Enum):
    OPT = "  optimization  "
    SAMPLE = "sampling"


class _NonStringEnum(Enum):
    OPTIMIZATION = 1
    SAMPLING = 2


class _SdkEnumStandIn(Enum):
    OPTIMIZATION = 10
    SAMPLING = 20


class _ModernNamespace:
    OPTIMIZATION = "optimization"
    SAMPLING = "sampling"


@pytest.mark.parametrize(
    "raw_mode, expected_attr, legacy_value",
    [
        ("optimization", "OPTIMIZATION", "quota"),
        ("  optimization  ", "OPTIMIZATION", "quota"),
        ("\tQUOTA\n", "OPTIMIZATION", "quota"),
        ("sampling", "SAMPLING", "sample"),
        ("  Sample ", "SAMPLING", "sample"),
        ("  SAMPLING\t", "SAMPLING", "sample"),
        (_StringModeEnum.OPT, "OPTIMIZATION", "quota"),
        (_StringModeEnum.QUOTA, "OPTIMIZATION", "quota"),
        (_StringModeEnum.SAMPLE, "SAMPLING", "sample"),
        (_StringModeEnum.SAMPLING, "SAMPLING", "sample"),
        (_StrSubclassModeEnum.OPT, "OPTIMIZATION", "quota"),
        (_StrSubclassModeEnum.SAMPLE, "SAMPLING", "sample"),
    ],
)
def test_normalize_task_mode_whitespace_and_enum_modern_and_legacy(
    monkeypatch, raw_mode, expected_attr, legacy_value
):
    # Modern Kaiwu 1.4.x style (TaskMode namespace present).
    monkeypatch.setattr(kw.cim, "TaskMode", _ModernNamespace, raising=False)
    assert compat.normalize_task_mode(raw_mode) == getattr(
        _ModernNamespace, expected_attr
    )

    # Legacy Kaiwu 1.3.1 style (TaskMode absent).
    monkeypatch.delattr(kw.cim, "TaskMode", raising=False)
    assert compat.normalize_task_mode(raw_mode) == legacy_value


def test_normalize_task_mode_none_preserves_default(monkeypatch):
    monkeypatch.setattr(kw.cim, "TaskMode", _ModernNamespace, raising=False)
    assert compat.normalize_task_mode(None) is None

    monkeypatch.delattr(kw.cim, "TaskMode", raising=False)
    assert compat.normalize_task_mode(None) is None


def test_normalize_task_mode_accepts_installed_sdk_enum_members(monkeypatch):
    monkeypatch.setattr(kw.cim, "TaskMode", _SdkEnumStandIn, raising=False)
    assert (
        compat.normalize_task_mode(_SdkEnumStandIn.OPTIMIZATION)
        is _SdkEnumStandIn.OPTIMIZATION
    )
    assert (
        compat.normalize_task_mode(_SdkEnumStandIn.SAMPLING)
        is _SdkEnumStandIn.SAMPLING
    )
    assert compat.normalize_task_mode("  quota ") is _SdkEnumStandIn.OPTIMIZATION
    assert compat.normalize_task_mode("sampling") is _SdkEnumStandIn.SAMPLING


def test_normalize_task_mode_falls_back_when_sdk_namespace_lacks_attr(monkeypatch):
    class _PartialTaskMode:
        OPTIMIZATION = "opt-only"

    monkeypatch.setattr(kw.cim, "TaskMode", _PartialTaskMode, raising=False)
    assert compat.normalize_task_mode("optimization") == "opt-only"
    assert compat.normalize_task_mode("sampling") == "sample"


@pytest.mark.parametrize(
    "bad_type_value",
    [
        123,
        0,
        3.14,
        True,
        False,
        b"optimization",
        ["optimization"],
        {"mode": "sampling"},
        object(),
        _NonStringEnum.OPTIMIZATION,
    ],
    ids=[
        "int",
        "zero",
        "float",
        "bool-true",
        "bool-false",
        "bytes",
        "list",
        "dict",
        "object",
        "unrelated-int-enum",
    ],
)
def test_normalize_task_mode_rejects_invalid_types_with_type_error(bad_type_value):
    with pytest.raises(TypeError, match="task mode"):
        compat.normalize_task_mode(bad_type_value)


@pytest.mark.parametrize(
    "bad_str_value",
    [
        "",
        "   ",
        "\t\n",
        "samplng",
        "opt",
        "optimization_extra",
        _StringModeEnum.UNKNOWN,
    ],
    ids=[
        "empty",
        "spaces",
        "whitespace",
        "typo",
        "short-alias",
        "unknown-suffix",
        "unknown-enum",
    ],
)
def test_normalize_task_mode_rejects_unknown_or_blank_modes_with_value_error(
    bad_str_value,
):
    with pytest.raises(ValueError, match="task mode"):
        compat.normalize_task_mode(bad_str_value)


def test_solve_qubo_kaiwu_cim_integration_with_normalized_and_invalid_task_modes(
    monkeypatch, tmp_path
):
    signature = inspect.signature(kw.cim.CIMOptimizer)
    captured_modes = []

    class _OfflineCIM:
        def __init__(self, **kwargs):
            signature.bind(**kwargs)
            captured_modes.append(kwargs.get("task_mode"))

        def solve(self, matrix):
            # Return a single valid spin row of matching length.
            return np.ones((1, matrix.shape[0]), dtype=int)

    monkeypatch.setattr(kw.cim, "CIMOptimizer", _OfflineCIM)
    monkeypatch.setattr(kw.common.CheckpointManager, "save_dir", None)

    expected_opt = (
        kw.cim.TaskMode.OPTIMIZATION if hasattr(kw.cim, "TaskMode") else "quota"
    )
    expected_samp = (
        kw.cim.TaskMode.SAMPLING if hasattr(kw.cim, "TaskMode") else "sample"
    )

    qubo.solve_qubo(
        np.zeros((2, 2)),
        np.array([-2.0, 4.0]),
        np.array([0, 0]),
        solver="kaiwu_cim",
        target_precision=4,
        max_precision=4,
        max_bits=32,
        save_dir=tmp_path,
        task_mode="  OPTIMIZATION  ",
    )
    qubo.solve_qubo(
        np.zeros((2, 2)),
        np.array([-2.0, 4.0]),
        np.array([0, 0]),
        solver="kaiwu_cim",
        target_precision=4,
        max_precision=4,
        max_bits=32,
        save_dir=tmp_path,
        task_mode=_StringModeEnum.SAMPLING,
    )
    assert captured_modes == [expected_opt, expected_samp]

    with pytest.raises(ValueError, match="task mode"):
        qubo.solve_qubo(
            np.zeros((2, 2)),
            np.array([-2.0, 4.0]),
            np.array([0, 0]),
            solver="kaiwu_cim",
            target_precision=4,
            max_precision=4,
            max_bits=32,
            save_dir=tmp_path,
            task_mode="   ",
        )

    with pytest.raises(RuntimeError, match="TypeError"):
        qubo.solve_qubo(
            np.zeros((2, 2)),
            np.array([-2.0, 4.0]),
            np.array([0, 0]),
            solver="kaiwu_cim",
            target_precision=4,
            max_precision=4,
            max_bits=32,
            save_dir=tmp_path,
            task_mode=123,
        )
