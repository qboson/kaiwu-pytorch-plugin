"""Credential-safe activation boundary for the feature-selection examples."""

from pathlib import Path
import runpy
import sys
import traceback
from types import ModuleType
from unittest.mock import Mock

import pytest


initialize_license = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "example/feature_selection/kaiwu_license.py")
)["_init_kaiwu_license_from_env"]


@pytest.fixture
def license_manager(monkeypatch):
    """Stub only the SDK activation module; no SDK install or network is needed."""
    sdk = ModuleType("kaiwu")
    sdk.license = ModuleType("kaiwu.license")
    sdk.license.init = Mock()
    monkeypatch.setitem(sys.modules, "kaiwu", sdk)
    monkeypatch.setitem(sys.modules, "kaiwu.license", sdk.license)
    return sdk.license


@pytest.fixture
def credentials(monkeypatch):
    monkeypatch.setenv("LICENSE_USER_ID", "synthetic-user")
    monkeypatch.setenv("LICENSE_SDK_CODE", "synthetic-code")


@pytest.mark.usefixtures("credentials")
def test_activation_failure_hides_sdk_diagnostics(monkeypatch, capsys, license_manager):
    def fail(user_id, sdk_code):
        assert (user_id, sdk_code) == ("synthetic-user", "synthetic-code")
        print("synthetic-sdk-stdout")
        print("synthetic-sdk-stderr", file=sys.stderr)
        raise ValueError("synthetic-sdk-exception")

    monkeypatch.setattr(license_manager, "init", fail)
    with pytest.raises(RuntimeError) as caught:
        initialize_license()

    message = str(caught.value)
    assert message == (
        "Kaiwu license initialization failed. Check whether LICENSE_USER_ID "
        "and LICENSE_SDK_CODE are correct, and whether the machine can reach "
        "the Kaiwu license server."
    )
    formatted = "".join(traceback.format_exception(
        type(caught.value), caught.value, caught.value.__traceback__
    ))
    captured = capsys.readouterr()
    assert (captured.out, captured.err, "synthetic-sdk-exception" in formatted) == (
        "", "", False
    )
    assert message in formatted
    print("caller stdout")
    print("caller stderr", file=sys.stderr)
    restored = capsys.readouterr()
    assert (restored.out, restored.err) == ("caller stdout\n", "caller stderr\n")


@pytest.mark.usefixtures("credentials")
def test_successful_activation_preserves_arguments_and_restores_streams(
        monkeypatch, capsys, license_manager):
    def activate(user_id, sdk_code):
        assert (user_id, sdk_code) == ("synthetic-user", "synthetic-code")
        print("synthetic-sdk-stdout")
        print("synthetic-sdk-stderr", file=sys.stderr)

    initializer = Mock(side_effect=activate)
    monkeypatch.setattr(license_manager, "init", initializer)
    assert initialize_license() is None
    initializer.assert_called_once_with("synthetic-user", "synthetic-code")
    print("caller stdout")
    print("caller stderr", file=sys.stderr)
    captured = capsys.readouterr()
    assert (captured.out, captured.err) == ("caller stdout\n", "caller stderr\n")


@pytest.mark.parametrize("user_id,sdk_code", [
    (None, None), (None, "code"), ("user", None), ("", "code"), ("user", ""),
])
def test_incomplete_credentials_do_not_activate(
        monkeypatch, user_id, sdk_code, license_manager):
    for name, value in [("LICENSE_USER_ID", user_id), ("LICENSE_SDK_CODE", sdk_code)]:
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    initializer = Mock()
    monkeypatch.setattr(license_manager, "init", initializer)
    assert initialize_license() is None
    initializer.assert_not_called()
