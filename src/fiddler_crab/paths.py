#!/usr/bin/env python3

"""
Project-root location for code that reads committed configs and data.

The package is installed editable (``uv sync``), so the checkout root is two
levels above this package: ``<root>/src/fiddler_crab/paths.py``. Configs under
``configs/`` and demo data are not package data; code that needs them resolves
them from :data:`PROJECT_ROOT`.

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
from pathlib import Path

# ============================================================
# CONSTANTS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
