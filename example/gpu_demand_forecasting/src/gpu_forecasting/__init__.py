"""GPU demand forecasting: customer package for conditional CRBM, Ising sampling and probabilistic calibration.

This package provides the frozen research implementation as an independently installable
algorithm library. Core mathematical routines use NumPy float64; only optional Residual
LSTM training/inference requires PyTorch. Importing the package does not read raw data,
load weights, or call any external SDK.
"""

__version__ = "1.2.3"
ALGORITHM_VERSION = "CRBM_PHASE2_FINAL_PREDICTIVE_SCIENCE_V5_0"
PACKAGE_STATUS = "FINAL_SOFTWARE_REVIEW_CANDIDATE"

from .crbm import CRBM, initialise_crbm
from .encoding import DDAHCodec, construct_ddah, gray_bits_to_codes, codes_to_gray_bits

__all__ = [
    "ALGORITHM_VERSION",
    "CRBM",
    "DDAHCodec",
    "PACKAGE_STATUS",
    "__version__",
    "codes_to_gray_bits",
    "construct_ddah",
    "gray_bits_to_codes",
    "initialise_crbm",
]
