#!/usr/bin/env python3

"""
``python -m fiddler_crab`` runs the ``crab`` command line.

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import sys

# ----- local modules -----
from fiddler_crab.cli import main

# ============================================================
# __main__
# ============================================================

if __name__ == "__main__":

    sys.exit(main())
