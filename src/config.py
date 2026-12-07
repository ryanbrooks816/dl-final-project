"""Paths and camera settings shared by the notebooks and runners."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data"
NTR_SYN_ROOT = DATA_ROOT / "ntr" / "syn"
NTR_REAL_ROOT = DATA_ROOT / "ntr" / "real"
RCTRANS_ROOT = DATA_ROOT / "rctrans"
RC_CALIBRATION_ROOT = DATA_ROOT / "rc_calibration"
TRANSPARENT_SHAPES_ROOT = DATA_ROOT / "transparent_shapes"
NETO_ROOT = DATA_ROOT / "neto"
RELIABILITY_ROOT = DATA_ROOT / "reliability"
TARGET = (0.0, 0.0, 0.5)  # Approximate object center in normalized coordinates
STRATEGIES = ("uniform", "clustered", "random", "elevation")
