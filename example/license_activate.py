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

Example notebooks import ``ensure_license`` from this module: it reuses
a valid cache (``[license] OK (cached)``), prompts for the credential
pair inside the cell when no cache is found
(``[license] OK (activated)``), and fails fast with the instructions
below on non-interactive runs (CI, piped stdin).

Requires the normal Kaiwu-PyTorch-Plugin installation; no extra
dependencies.  Credentials are never printed, logged, or written to any
file by this script.
"""
import getpass
import os
import sys

try:
    # Private SDK helper that reads the locally cached license.  It is not
    # part of the public API surface, so its availability may vary across
    # SDK versions; degrade gracefully when absent.
    from kaiwu.license._license_utils import (  # pylint: disable=import-error
        _read_license as read_cached_license,
    )
except ImportError:  # pragma: no cover - depends on the installed SDK
    read_cached_license = None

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
        raw = _hidden_input(f"Enter {key} ({aliases[0]}): ").strip()
        if not raw:
            sys.exit(f"error: {key} is empty; aborting without activation")
        values.append(raw)
    return values[0], values[1]


def _running_in_notebook() -> bool:
    """True when executing inside a Jupyter kernel process.

    The kernel imports ``ipykernel`` before user code runs, so the module
    is always present in ``sys.modules`` for code executed in a notebook
    cell; the same check stays False for plain scripts and CI.
    """
    return "ipykernel" in sys.modules


def _hidden_input(prompt: str) -> str:
    """Read a credential without echo where possible.

    ``getpass`` hides the echo on a real terminal and in notebook
    frontends that support hidden kernel input; where it cannot, it
    degrades to visible input, which still works inside a notebook cell
    (the kernel delivers the input box).  If no input can be read at all
    the underlying error propagates instead of hanging.
    """
    try:
        return getpass.getpass(prompt)
    except Exception:  # pylint: disable=broad-except
        return input(prompt)


def _stdin_is_tty() -> bool:
    """True when ``sys.stdin`` is an open interactive terminal."""
    stdin = sys.stdin
    if stdin is None or not hasattr(stdin, "isatty"):
        return False
    try:
        return bool(stdin.isatty())
    except (OSError, ValueError):
        return False


def acquire_credentials() -> tuple[str, str]:
    """Env variables first, prompts when interactive (TTY or notebook)."""
    env = {key: next((value for a in aliases
                      if (value := os.environ.get(a, "").strip())), "")
           for key, aliases in ENV_ALIASES.items()}
    if all(env.values()):
        return env["user_id"], env["sdk_code"]
    if os.environ.get("CI"):
        sys.exit(EXIT_HELP)
    if _running_in_notebook() or _stdin_is_tty():
        return prompt_credentials()
    sys.exit(EXIT_HELP)


def activate(user_id: str, sdk_code: str) -> None:
    # kaiwu/__init__.py does not import the license submodule, so the
    # attribute path kw.license fails; import explicitly like the docs do.
    from kaiwu.license import init  # pylint: disable=import-outside-toplevel

    init(user_id, sdk_code)


def verify() -> None:
    """Fresh-process proof that the cached license satisfies SDK checks.

    ``solve()`` is exactly the operation that triggers the interactive
    login prompt when no license is available, so a successful smoke
    solve demonstrates the cached license works with no credentials.
    """
    import io  # pylint: disable=import-outside-toplevel
    import numpy as np  # pylint: disable=import-outside-toplevel
    from kaiwu.classical import (  # pylint: disable=import-outside-toplevel
        SimulatedAnnealingOptimizer,
    )

    try:
        sampler = SimulatedAnnealingOptimizer(alpha=0.9, size_limit=5)
    except Exception:  # pylint: disable=broad-except
        # Never echo exception text that could embed credential fragments.
        sys.exit("error: SDK construction failed; run the activation step again")

    real_stdin = sys.stdin
    sys.stdin = io.StringIO()
    try:
        # The SDK prompts on stdin when the license is missing; feeding an
        # empty stream makes that path fail fast instead of hanging.
        try:
            sampler.solve(np.array([[0.0, 1.0], [1.0, 0.0]]))
        except Exception:  # pylint: disable=broad-except
            sys.exit("error: license check failed; run the activation step "
                     "first, then re-run --verify-only")
    finally:
        sys.stdin = real_stdin
    print("[verify] license OK; smoke solve returned an ndarray")


def ensure_license() -> str:
    """Entry point for the quick-start scripts (run_rbm.py / run_bm.py)
    and the example notebooks.

    Reuses a valid locally cached license when one can be read, so the
    examples run without re-activation.  Otherwise falls back to the
    explicit activation flow: environment credentials when present,
    hidden prompts in a terminal, in-cell prompts inside a Jupyter
    notebook (the kernel delivers the input boxes), and fail-fast with
    instructions on non-interactive runs (piped scripts, CI) instead of
    letting the SDK crash with ``ValueError: EOF when reading a line``.

    Prints the outcome centrally — ``[license] OK (cached)`` when a valid
    cached license was reused, ``[license] OK (activated)`` after a fresh
    activation — and returns the corresponding status string, so callers
    do not need their own status output.
    """
    if read_cached_license is not None:
        try:
            read_cached_license()
            print("[license] OK (cached)")
            return "cached"
        except Exception:  # pylint: disable=broad-except
            # Any cache-read anomaly (missing, expired, unreadable) simply
            # degrades to the explicit activation flow below.
            pass
    activate(*acquire_credentials())
    print("[license] OK (activated)")
    return "activated"


def main() -> None:
    if "--verify-only" in sys.argv[1:]:
        verify()
        return
    user_id, sdk_code = acquire_credentials()
    activate(user_id, sdk_code)
    print("[init] kaiwu.license.init() returned without error")
    verify()


if __name__ == "__main__":
    main()
