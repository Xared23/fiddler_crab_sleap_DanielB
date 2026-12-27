#!/usr/bin/env python3

"""
Tests for fiddler_crab.vlm.strips.render_strips on the synthetic stripe video.

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
from pathlib import Path

# ----- numerics -----
import numpy as np
import pandas as pd
import pytest
from PIL import Image

# ----- local modules -----
from fiddler_crab.review.blind_sample import write_strip
from fiddler_crab.vlm.strips import render_strips

# ============================================================
# HELPERS
# ============================================================


def pilot_folder(folder: Path) -> Path:
    """A two-track pilot output: tracks.csv and track_points.csv.gz on the 128 x 64 video."""
    folder.mkdir()
    pd.DataFrame({"track": [7, 9], "start": [20, 100], "end": [60, 150],
                  "duration_s": [41 / 29.97, 51 / 29.97]}).to_csv(folder / "tracks.csv", index=False)
    rows = [{"track": 7, "frame": f, "x": 40.0, "y": 32.0, "kind": "real"} for f in range(20, 61)]
    rows += [{"track": 9, "frame": f, "x": 90.0, "y": 30.0, "kind": "real" if f % 5 else "interp"}
             for f in range(100, 151)]
    pd.DataFrame(rows).to_csv(folder / "track_points.csv.gz", index=False)
    return folder

# ============================================================
# TESTS
# ============================================================


def test_render_strips_draws_one_strip_per_track(grey_video: Path, tmp_path: Path) -> None:
    pilot = pilot_folder(tmp_path / "pilot")
    strips = render_strips(pilot, grey_video, [9, 7], tmp_path / "strips", n_frames=200)
    assert [s.item_id for s in strips] == ["T9", "T7"]
    sizes = {Image.open(s.image).size for s in strips}
    assert len(sizes) == 1, "both tracks have the full tile count, so the strips are the same size"
    assert write_strip is not None


def test_render_strips_refuses_unknown_or_repeated_tracks(grey_video: Path, tmp_path: Path) -> None:
    pilot = pilot_folder(tmp_path / "pilot")
    with pytest.raises(AssertionError, match="not in"):
        render_strips(pilot, grey_video, [7, 8], tmp_path / "strips", n_frames=200)
    with pytest.raises(AssertionError, match="distinct"):
        render_strips(pilot, grey_video, [7, 7], tmp_path / "strips", n_frames=200)
    assert not np.any([p.exists() for p in (tmp_path / "strips").glob("*.jpg")])
