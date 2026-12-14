"""Tests for example/license_activate.py and the quick-start license gate.

All SDK interactions are mocked: no real credentials, network, or
license cache is needed to run this module in CI.
"""
import importlib
import io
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


@pytest.fixture
def no_cached_license(monkeypatch):
    # Simulate a machine without a valid cached license so the activation
    # flow under test is reached deterministically, regardless of the local
    # SDK cache state of the machine running the tests.
    def _raise(*args, **kwargs):
        raise FileNotFoundError("no cached license (simulated)")

    monkeypatch.setattr(license_activate, "read_cached_license", _raise)


@pytest.fixture
def mock_init(monkeypatch):
    calls = []

    def fake_init(user_id, sdk_code):
        calls.append((user_id, sdk_code))

    monkeypatch.setattr("kaiwu.license.init", fake_init)
    return calls


def test_env_credentials_activate_without_prompt(
        monkeypatch, mock_init, no_cached_license):
    monkeypatch.setenv("USER_ID", "u-1")
    monkeypatch.setenv("SDK_CODE", "c-1")
    license_activate.ensure_license()
    assert mock_init == [("u-1", "c-1")]


def test_env_alias_kaiwu_prefix_accepted(
        monkeypatch, mock_init, no_cached_license):
    monkeypatch.setenv("KAIWU_USER_ID", "u-2")
    monkeypatch.setenv("KAIWU_SDK_CODE", "c-2")
    license_activate.ensure_license()
    assert mock_init == [("u-2", "c-2")]


def test_env_credentials_strip_surrounding_whitespace(
        monkeypatch, mock_init, no_env, no_cached_license):
    monkeypatch.setenv("USER_ID", "  u-space \r\n")
    monkeypatch.setenv("SDK_CODE", "\t c-space  ")
    license_activate.ensure_license()
    assert mock_init == [("u-space", "c-space")]


def test_whitespace_only_primary_env_falls_back_to_stripped_alias(
        monkeypatch, mock_init, no_env, no_cached_license):
    monkeypatch.setenv("USER_ID", "   ")
    monkeypatch.setenv("KAIWU_USER_ID", " u-alias ")
    monkeypatch.setenv("SDK_CODE", "\t")
    monkeypatch.setenv("KAIWU_SDK_CODE", " c-alias\n")
    license_activate.ensure_license()
    assert mock_init == [("u-alias", "c-alias")]


def test_interactive_tty_prompts_and_activates(
        monkeypatch, mock_init, no_env, no_cached_license):
    monkeypatch.setattr(sys, "stdin", _FakeStdin(tty=True))
    monkeypatch.setattr(license_activate.getpass, "getpass",
                        lambda prompt="": "secret-value")
    license_activate.ensure_license()
    assert mock_init == [("secret-value", "secret-value")]


def test_non_interactive_fails_fast_with_guidance(
        monkeypatch, no_env, no_cached_license):
    monkeypatch.setattr(sys, "stdin", _FakeStdin(tty=False))
    with pytest.raises(SystemExit) as exc:
        license_activate.ensure_license()
    message = str(exc.value)
    assert "license_activate.py" in message
    assert "USER_ID" in message and "SDK_CODE" in message


def test_missing_stdin_fails_fast_with_guidance(
        monkeypatch, no_env, no_cached_license):
    monkeypatch.setattr(sys, "stdin", None)
    with pytest.raises(SystemExit) as exc:
        license_activate.ensure_license()
    message = str(exc.value)
    assert "license_activate.py" in message
    assert "USER_ID" in message and "SDK_CODE" in message


def test_closed_stdin_fails_fast_with_guidance(
        monkeypatch, no_env, no_cached_license):
    closed = io.StringIO()
    closed.close()
    monkeypatch.setattr(sys, "stdin", closed)
    with pytest.raises(SystemExit) as exc:
        license_activate.ensure_license()
    message = str(exc.value)
    assert "license_activate.py" in message
    assert "USER_ID" in message and "SDK_CODE" in message


def test_ci_environment_fails_even_on_tty(
        monkeypatch, no_env, no_cached_license):
    monkeypatch.setenv("CI", "1")
    monkeypatch.setattr(sys, "stdin", _FakeStdin(tty=True))
    with pytest.raises(SystemExit):
        license_activate.ensure_license()


def test_partial_env_still_fails_fast(
        monkeypatch, no_env, no_cached_license):
    monkeypatch.setenv("USER_ID", "u-only")
    monkeypatch.setattr(sys, "stdin", _FakeStdin(tty=False))
    with pytest.raises(SystemExit):
        license_activate.ensure_license()


def test_valid_cache_short_circuits_activation(monkeypatch, mock_init):
    monkeypatch.setattr(
        license_activate, "read_cached_license",
        lambda *args, **kwargs: ({"user_id": "cached"}, "cached-code"))
    license_activate.ensure_license()
    assert mock_init == []  # no re-activation while the cache is valid


def test_unreadable_cache_falls_back_to_activation(monkeypatch, mock_init):
    def _broken(*args, **kwargs):
        raise RuntimeError("cache corrupted (simulated)")

    monkeypatch.setattr(license_activate, "read_cached_license", _broken)
    monkeypatch.setenv("USER_ID", "u-4")
    monkeypatch.setenv("SDK_CODE", "c-4")
    license_activate.ensure_license()
    assert mock_init == [("u-4", "c-4")]


def test_missing_cache_helper_falls_back_to_activation(
        monkeypatch, mock_init):
    # Older/newer SDK versions may not ship the private cache reader; the
    # helper must then degrade to the plain activation flow.
    monkeypatch.setattr(license_activate, "read_cached_license", None)
    monkeypatch.setenv("USER_ID", "u-5")
    monkeypatch.setenv("SDK_CODE", "c-5")
    license_activate.ensure_license()
    assert mock_init == [("u-5", "c-5")]


def test_cache_hit_reports_cached_status(monkeypatch, mock_init, capsys):
    monkeypatch.setattr(
        license_activate, "read_cached_license",
        lambda *args, **kwargs: ({"user_id": "cached"}, "cached-code"))
    status = license_activate.ensure_license()
    assert status == "cached"
    assert mock_init == []
    assert "[license] OK (cached)" in capsys.readouterr().out


def test_activation_reports_activated_status(
        monkeypatch, mock_init, no_cached_license, capsys):
    monkeypatch.setenv("USER_ID", "u-6")
    monkeypatch.setenv("SDK_CODE", "c-6")
    status = license_activate.ensure_license()
    assert status == "activated"
    assert "[license] OK (activated)" in capsys.readouterr().out


def test_notebook_prompts_in_cell_and_activates(
        monkeypatch, mock_init, no_env, no_cached_license, capsys):
    # Simulate a Jupyter kernel process: ipykernel present in sys.modules,
    # stdin NOT a tty (kernel-delivered stdin).  The gate must prompt
    # in-cell instead of exiting, and report the activated status.
    monkeypatch.setitem(sys.modules, "ipykernel", type(sys)("ipykernel"))
    monkeypatch.setattr(sys, "stdin", _FakeStdin(tty=False))
    answers = iter(["nb-user", "nb-code"])
    monkeypatch.setattr(license_activate, "_hidden_input",
                        lambda prompt: next(answers))
    status = license_activate.ensure_license()
    assert mock_init == [("nb-user", "nb-code")]
    assert status == "activated"


def test_notebook_ci_environment_still_fails_fast(
        monkeypatch, no_env, no_cached_license):
    # A notebook-style process under CI must keep the fail-fast guard.
    monkeypatch.setitem(sys.modules, "ipykernel", type(sys)("ipykernel"))
    monkeypatch.setenv("CI", "1")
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
