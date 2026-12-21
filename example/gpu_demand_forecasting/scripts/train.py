"""CLI wrapper equivalent to ``python -m gpu_forecasting train``."""
from __future__ import annotations

import sys

from gpu_forecasting.cli import main

if __name__ == "__main__":
    sys.exit(main(["train", *sys.argv[1:]]))
