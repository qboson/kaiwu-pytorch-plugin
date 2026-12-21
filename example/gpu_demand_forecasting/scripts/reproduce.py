"""CLI wrapper equivalent to ``python -m gpu_forecasting reproduce``."""
from __future__ import annotations

import sys

from gpu_forecasting.cli import main

if __name__ == "__main__":
    sys.exit(main(["reproduce", *sys.argv[1:]]))
