"""Setup shared by the notebooks in this directory."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data" / "data" / "syn"
TARGET = (0.0, 0.0, 0.5)  # Approximate object center in normalized coordinates
STRATEGIES = ("uniform", "clustered", "random", "elevation")
