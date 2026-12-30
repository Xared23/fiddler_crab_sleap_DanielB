#!/usr/bin/env python3

"""
Golden equivalence of fiddler_crab.tracklets.male with the frozen derive_tracks.

``legacy/scripts/prediction_finalize.py`` is sha256-pinned and stays
byte-identical. Its ``derive_tracks`` and the package copy track the committed
300-frame demo predictions, with and without a water polygon; the tracked SLP,
both parquet files and the receipt must be the same bytes.

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
from pathlib import Path
from typing import List, Optional

# ----- testing -----
import pytest
from frozen import frozen_module
from test_male import CONFIG, HEIGHT, RAW, WATER, WIDTH

# ----- local modules -----
from fiddler_crab.tracklets import male

# ============================================================
# CONSTANTS
# ============================================================

pytestmark = pytest.mark.golden
FILES = ["Crab_Cam_2_2.tracked.slp", "TRACKLETS_COMPLETE.json", "observations.parquet", "tracklets.parquet"]

# ============================================================
# TESTS
# ============================================================


@pytest.mark.parametrize("polygon", [None, WATER], ids=["no-water", "water"])
def test_derive_tracks_matches_frozen(tmp_path: Path, polygon: Optional[List]) -> None:
    with frozen_module("prediction_finalize.py") as old:
        theirs = old.derive_tracks(RAW, tmp_path / "old", "Crab_Cam_2_2", dict(CONFIG), WIDTH, HEIGHT, polygon)
    ours = male.derive_tracks(RAW, tmp_path / "new", "Crab_Cam_2_2", dict(CONFIG), WIDTH, HEIGHT, polygon)
    assert ours == theirs
    assert sorted(p.name for p in (tmp_path / "new").iterdir()) == FILES
    for name in FILES:
        assert (tmp_path / "new" / name).read_bytes() == (tmp_path / "old" / name).read_bytes(), name
