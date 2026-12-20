"""Project-wide paths and constants, defined in one place."""

from __future__ import annotations

from pathlib import Path

# src/superconductor_tc/config.py -> parents[2] is the repository root.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
CHECKSUM_FILE = DATA_DIR / "checksums.sha256"

# Liquid nitrogen boils at 77 K. Superconductors with Tc above this can be cooled
# cheaply, which is what makes them commercially interesting.
LIQUID_NITROGEN_K = 77.0
