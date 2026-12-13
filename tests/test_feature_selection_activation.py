"""Check the feature-selection CLI's SDK activation diagnostics."""

from pathlib import Path
import runpy
import sys
import traceback
from unittest.mock import Mock

import kaiwu.license as license_manager
import pytest


EXAMPLE = Path(__file__).resolve().parents[1] / "example" / "feature_selection"


def test_activation_failure_hides_sdk_diagnostics(monkeypatch, capsys):
    """Keep an actionable error without echoing activation credentials."""
    monkeypatch.setenv("LICENSE_USER_ID", "synthetic-user-id")
    monkeypatch.setenv("LICENSE_SDK_CODE", "synthetic-sdk-code")

    def failing_sdk(user_id, sdk_code):
        print(user_id)
        print(sdk_code, file=sys.stderr)
        raise ValueError(sdk_code)

    monkeypatch.setattr(license_manager, "init", failing_sdk)
    activate = runpy.run_path(str(EXAMPLE / "kaiwu_license.py"))["_init_kaiwu_license_from_env"]
    with pytest.raises(RuntimeError, match="Kaiwu license initialization failed") as failure:
        activate()

    captured = capsys.readouterr()
    diagnostic = "".join(traceback.format_exception(failure.value))
    assert "synthetic-user-id" not in captured.out
    assert "synthetic-sdk-code" not in captured.err
    assert "synthetic-sdk-code" not in diagnostic


def test_activation_forwards_credentials_without_network(monkeypatch):
    """Continue passing configured values to the SDK exactly once."""
    monkeypatch.setenv("LICENSE_USER_ID", "test-user")
    monkeypatch.setenv("LICENSE_SDK_CODE", "test-code")
    sdk_init = Mock()
    monkeypatch.setattr(license_manager, "init", sdk_init)
    activate = runpy.run_path(str(EXAMPLE / "kaiwu_license.py"))["_init_kaiwu_license_from_env"]
    activate()
    sdk_init.assert_called_once_with("test-user", "test-code")
