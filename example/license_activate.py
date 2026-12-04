"""Activate the Kaiwu SDK license for running the examples.

Run from the repository root:

    python example/license_activate.py            # interactive activation
    python example/license_activate.py --verify-only   # check a cached license

Credentials come from platform.qboson.com (Kaiwu SDK page) as a
``user_id`` / ``sdk_code`` pair.  One successful activation is cached
locally by the SDK and reused by later runs; re-run the script only if
the SDK starts asking for login again.  Alternatively, set the
``USER_ID`` and ``SDK_CODE`` environment variables as described in
``docs/source/getting_started/installation.md``.

Requires the normal Kaiwu-PyTorch-Plugin installation; no extra
dependencies.  Credentials are never printed, logged, or written to any
file by this script.
"""
from contextlib import redirect_stderr, redirect_stdout
import getpass
from io import StringIO
import os
import sys

ENV_ALIASES = {
    "user_id": ("USER_ID", "KAIWU_USER_ID"),
    "sdk_code": ("SDK_CODE", "KAIWU_SDK_CODE"),
}

EXIT_HELP = (
    "This example needs a Kaiwu SDK license to run.\n"
    "1. Run the interactive activation helper once:\n"
    "       python example/license_activate.py\n"
    "2. Or export credentials before running (see\n"
    "   docs/source/getting_started/installation.md, section 'Kaiwu SDK\n"
    "   Configuration & License'):\n"
    "       export USER_ID=\"<your-user-id>\"\n"
    "       export SDK_CODE=\"<your-sdk-code>\""
)


def prompt_credentials() -> tuple[str, str]:
    """Read the credential pair via hidden prompts (never echoed)."""
    values = []
    for key, aliases in ENV_ALIASES.items():
        raw = getpass.getpass(f"Enter {key} ({aliases[0]}): ").strip()
        if not raw:
            sys.exit(f"error: {key} is empty; aborting without activation")
        values.append(raw)
    return values[0], values[1]


def _environment_credentials() -> tuple[str, str]:
    env = {key: next((os.environ[a] for a in aliases
                      if os.environ.get(a, "").strip()), "")
           for key, aliases in ENV_ALIASES.items()}
    return env["user_id"], env["sdk_code"]


def acquire_credentials() -> tuple[str, str]:
    """Env variables first, hidden prompts when running on a TTY."""
    user_id, sdk_code = _environment_credentials()
    if user_id and sdk_code:
        return user_id, sdk_code
    if sys.stdin.isatty() and not os.environ.get("CI"):
        return prompt_credentials()
    sys.exit(EXIT_HELP)


def activate(user_id: str, sdk_code: str) -> None:
    """Activate the SDK with the supplied credential pair."""
    # kaiwu/__init__.py does not import the license submodule, so the
    # attribute path kw.license fails; import explicitly like the docs do.
    from kaiwu.license import init  # pylint: disable=import-outside-toplevel

    init(user_id, sdk_code)


def _cached_license_error() -> str | None:
    """Check the SDK cache without displaying or answering an SDK prompt."""
    import numpy as np  # pylint: disable=import-outside-toplevel
    from kaiwu.classical import (  # pylint: disable=import-outside-toplevel
        SimulatedAnnealingOptimizer,
    )

    real_stdin = sys.stdin
    sys.stdin = StringIO()
    try:
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            try:
                sampler = SimulatedAnnealingOptimizer(alpha=0.9, size_limit=5)
            except (Exception, SystemExit):  # pylint: disable=broad-except
                return "error: SDK construction failed; run the activation step again"
            try:
                sampler.solve(np.array([[0.0, 1.0], [1.0, 0.0]]))
            except (Exception, SystemExit):  # pylint: disable=broad-except
                return ("error: license check failed; run the activation step "
                        "first, then re-run --verify-only")
    finally:
        sys.stdin = real_stdin
    return None


def verify() -> None:
    """Run a non-interactive smoke solve to verify a cached license."""
    error = _cached_license_error()
    if error is not None:
        sys.exit(error)
    print("[verify] license OK; smoke solve returned an ndarray")


def ensure_license() -> None:
    """Entry point for the quick-start scripts (run_rbm.py / run_bm.py).

    Uses environment credentials or reuses a working SDK cache. Without
    either, it prompts on a TTY and provides instructions on non-interactive runs
    (scripts, CI, notebooks) instead of letting the SDK crash with
    ``ValueError: EOF when reading a line``.
    """
    if not any(_environment_credentials()) and _cached_license_error() is None:
        return
    user_id, sdk_code = acquire_credentials()
    activate(user_id, sdk_code)


def main() -> None:
    """Handle explicit activation and cache verification commands."""
    if "--verify-only" in sys.argv[1:]:
        verify()
        return
    user_id, sdk_code = acquire_credentials()
    activate(user_id, sdk_code)
    print("[init] kaiwu.license.init() returned without error")
    verify()


if __name__ == "__main__":
    main()
