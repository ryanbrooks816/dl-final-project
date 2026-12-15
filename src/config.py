"""Paths and camera settings shared by the notebooks and runners."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data"
NTR_SYN_ROOT = DATA_ROOT / "ntr" / "syn"
NTR_REAL_ROOT = DATA_ROOT / "ntr" / "real"
RCTRANS_ROOT = DATA_ROOT / "rctrans"
TRANSPARENT_SHAPES_ROOT = DATA_ROOT / "transparent_shapes"
TARGET = (0.0, 0.0, 0.5)  # Approximate object center in normalized coordinates
STRATEGIES = ("uniform", "clustered", "random", "elevation")
