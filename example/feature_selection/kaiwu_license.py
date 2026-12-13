from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import os


def _init_kaiwu_license_from_env() -> None:
    """Initialize the Kaiwu license from environment variables.

    SDK output and exception details may contain credentials; expose only
    setup guidance if activation fails.

    Raises:
        RuntimeError: If Kaiwu license initialization fails.
    """
    user_id = os.environ.get("LICENSE_USER_ID")
    sdk_code = os.environ.get("LICENSE_SDK_CODE")
    if not user_id or not sdk_code:
        return

    try:
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            import kaiwu.license as license_manager

            license_manager.init(user_id, sdk_code)
    except Exception:
        raise RuntimeError(
            "Kaiwu license initialization failed. Check whether LICENSE_USER_ID "
            "and LICENSE_SDK_CODE are correct, and whether the machine can reach "
            "the Kaiwu license server."
        ) from None
