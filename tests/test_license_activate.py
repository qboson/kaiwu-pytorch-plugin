"""Tests for example/license_activate.py and the quick-start license gate.

All SDK interactions are mocked: no real credentials, network, or
license cache is needed to run this module in CI.
"""
import importlib
import re
import sys
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parent.parent / "example"
sys.path.insert(0, str(EXAMPLES))

license_activate = importlib.import_module("license_activate")


class _FakeStdin:
    def __init__(self, tty):
        self._tty = tty

    def isatty(self):
        return self._tty


@pytest.fixture
def no_env(monkeypatch):
    for aliases in license_activate.ENV_ALIASES.values():
        for alias in aliases:
            monkeypatch.delenv(alias, raising=False)
    # CI runners (GitHub Actions, etc.) export CI=... globally; the helper's
    # fail-fast guard honors it, so the interactive-path tests must clear it
    # together with the credential variables to reach the prompt branch.
    monkeypatch.delenv("CI", raising=False)

    class MissingCacheSampler:
        def __init__(self, **kwargs):
            pass

        def solve(self, matrix):
            raise RuntimeError("no cached license")

    monkeypatch.setattr("kaiwu.classical.SimulatedAnnealingOptimizer", MissingCacheSampler)


@pytest.fixture
def mock_init(monkeypatch):
    calls = []

    def fake_init(user_id, sdk_code):
        calls.append((user_id, sdk_code))

    monkeypatch.setattr("kaiwu.license.init", fake_init)
    return calls


def test_env_credentials_activate_without_prompt(monkeypatch, mock_init):
    monkeypatch.setenv("USER_ID", "u-1")
    monkeypatch.setenv("SDK_CODE", "c-1")
    license_activate.ensure_license()
    assert mock_init == [("u-1", "c-1")]


def test_env_alias_kaiwu_prefix_accepted(monkeypatch, mock_init):
    monkeypatch.setenv("KAIWU_USER_ID", "u-2")
    monkeypatch.setenv("KAIWU_SDK_CODE", "c-2")
    license_activate.ensure_license()
    assert mock_init == [("u-2", "c-2")]


@pytest.mark.parametrize("tty", [False, True])
def test_quick_start_reuses_cached_license_without_credentials(
    monkeypatch, mock_init, no_env, capsys, tty
):
    import numpy as np

    smoke_calls = []
    original_stdin = _FakeStdin(tty=tty)
    monkeypatch.setattr(sys, "stdin", original_stdin)

    def reject_prompt(*args, **kwargs):
        pytest.fail("a cached license should not require another prompt")

    monkeypatch.setattr(license_activate.getpass, "getpass", reject_prompt)

    class CachedLicenseSampler:
        def __init__(self, **kwargs):
            assert sys.stdin.read() == ""

        def solve(self, matrix):
            smoke_calls.append(matrix.shape)
            print("SDK smoke diagnostic")
            return np.zeros((1, 2))

    monkeypatch.setattr("kaiwu.classical.SimulatedAnnealingOptimizer", CachedLicenseSampler)
    license_activate.ensure_license()

    assert smoke_calls == [(2, 2)]
    assert not mock_init
    assert sys.stdin is original_stdin
    assert "SDK smoke diagnostic" not in capsys.readouterr().out


def test_interactive_tty_prompts_and_activates(monkeypatch, mock_init, no_env):
    monkeypatch.setattr(sys, "stdin", _FakeStdin(tty=True))
    monkeypatch.setattr(license_activate.getpass, "getpass",
                        lambda prompt="": "secret-value")
    license_activate.ensure_license()
    assert mock_init == [("secret-value", "secret-value")]


def test_non_interactive_fails_fast_with_guidance(monkeypatch, no_env):
    monkeypatch.setattr(sys, "stdin", _FakeStdin(tty=False))
    with pytest.raises(SystemExit) as exc:
        license_activate.ensure_license()
    message = str(exc.value)
    assert "license_activate.py" in message
    assert "USER_ID" in message and "SDK_CODE" in message


def test_ci_environment_fails_even_on_tty(monkeypatch, no_env):
    monkeypatch.setenv("CI", "1")
    monkeypatch.setattr(sys, "stdin", _FakeStdin(tty=True))
    with pytest.raises(SystemExit):
        license_activate.ensure_license()


def test_partial_env_still_fails_fast(monkeypatch, no_env):
    monkeypatch.setenv("USER_ID", "u-only")
    monkeypatch.setattr(sys, "stdin", _FakeStdin(tty=False))
    with pytest.raises(SystemExit):
        license_activate.ensure_license()


def test_verify_reports_cached_license(monkeypatch, capsys):
    class FakeSampler:
        def __init__(self, **kwargs):
            pass

        def solve(self, matrix):
            import numpy as np

            return np.zeros(2)

    monkeypatch.setattr("kaiwu.classical.SimulatedAnnealingOptimizer",
                        FakeSampler)
    license_activate.verify()
    assert "license OK" in capsys.readouterr().out


def test_verify_fails_fast_when_license_missing(monkeypatch):
    class PromptingSampler:
        def __init__(self, **kwargs):
            pass

        def solve(self, matrix):
            raise RuntimeError("simulated license prompt")

    monkeypatch.setattr("kaiwu.classical.SimulatedAnnealingOptimizer",
                        PromptingSampler)
    with pytest.raises(SystemExit, match="license check failed"):
        license_activate.verify()


@pytest.mark.parametrize("script", ["run_bm.py", "run_rbm.py"])
def test_quick_start_scripts_wire_the_gate(script):
    source = (EXAMPLES / script).read_text(encoding="utf-8")
    assert "ensure_license()" in source
    # the gate must run before any model/sampler construction
    assert source.index("ensure_license()") < source.index("SimulatedAnnealingOptimizer(")
    # no leftover commented license wiring
    assert not re.search(r"#\s*(这里)?添加licence|添加licence认证", source)
