#!/usr/bin/env python3

"""
Tests for fiddler_crab.review.identity_sheets (gap finding and sampling; no video).

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
from pathlib import Path
from typing import List

# ----- numerics -----
import numpy as np
import pandas as pd
import pytest

# ----- testing -----
from hypothesis import example, given, settings
from hypothesis import strategies as st

# ----- local modules -----
from fiddler_crab.review import identity_sheets as s

# ============================================================
# HELPERS
# ============================================================


def points_from(frames_per_track: List[List[int]]) -> pd.DataFrame:
    """Real detections at the given frames, one track per list."""
    rows = [(t, f, 10.0 * t, float(f), 0.5, "real") for t, fr in enumerate(frames_per_track) for f in fr]
    return pd.DataFrame(rows, columns=["track", "frame", "x", "y", "score", "kind"])


frame_sets = st.lists(st.sets(st.integers(100, 2000), min_size=1, max_size=40).map(sorted),
                      min_size=1, max_size=5)

# ============================================================
# track_gaps
# ============================================================


@settings(max_examples=80, deadline=None)
@given(tracks=frame_sets)
def test_track_gaps_matches_a_per_track_diff(tracks):
    g = s.track_gaps(points_from(tracks))
    # oracle: consecutive differences of each track's sorted real frames
    want = [(t, a, b) for t, fr in enumerate(tracks) for a, b in zip(fr, fr[1:]) if b - a > 1]
    assert sorted(zip(g["track"], g["f0"], g["f1"])) == sorted(want)
    assert (g["missing"] == g["f1"] - g["f0"] - 1).all() and (g["missing"] >= 1).all()


def test_track_gaps_ignores_interpolated_rows():
    p = points_from([[10, 20]])
    interp = pd.DataFrame([(0, f, 0.0, 0.0, np.nan, "interp") for f in range(11, 20)], columns=p.columns)
    g = s.track_gaps(pd.concat([p, interp]))
    assert g[["f0", "f1", "missing"]].values.tolist() == [[10, 20, 9]]

# ============================================================
# pick_events
# ============================================================


def tracks_table(n: int, duration: float = 60.0, flagged: int = -1) -> pd.DataFrame:
    """``tracks.csv``-like table; track ``flagged`` gets the motionless flag."""
    t = pd.DataFrame({"track": range(n), "duration_s": duration, "motionless": False, "weak": False,
                      "male_overlap": False, "flicker": False})
    t.loc[t["track"] == flagged, "motionless"] = True
    return t


@settings(max_examples=60, deadline=None)
@given(tracks=frame_sets, n_each=st.integers(1, 5), seed=st.integers(0, 1000))
def test_pick_events_respects_strata_and_counts(tracks, n_each, seed):
    g = s.track_gaps(points_from(tracks))
    ev = s.pick_events(g, tracks_table(len(tracks)), n_each, 30.0, seed)
    for kind, lo, hi in (("fill", s.FILL_MIN, s.FILL_MAX), ("burrow", s.BURROW_MIN, s.BURROW_LONG - 1),
                         ("burrow_long", s.BURROW_LONG, 10**9)):
        pool = ((g["missing"] >= lo) & (g["missing"] <= hi)).sum()
        sel = ev[ev["kind"] == kind]
        assert len(sel) == min(n_each, pool)
        assert ((sel["missing"] >= lo) & (sel["missing"] <= hi)).all()
    # seeded: the same call gives the same sample
    assert ev.equals(s.pick_events(g, tracks_table(len(tracks)), n_each, 30.0, seed))


def test_pick_events_skips_flagged_and_short_tracks():
    g = s.track_gaps(points_from([[100, 108], [100, 108], [100, 108]]))
    t = tracks_table(3, flagged=1)
    t.loc[2, "duration_s"] = 5.0
    ev = s.pick_events(g, t, 5, 30.0, 0)
    assert ev["track"].tolist() == [0]

# ============================================================
# tile_frames
# ============================================================


@given(f0=st.integers(100, 5000), gap=st.integers(2, 400))
def test_tile_frames_brackets_the_gap(f0, gap):
    f1 = f0 + gap
    fr = s.tile_frames(f0, f1)
    assert fr == sorted(set(fr))
    assert {f0 - s.CONTEXT, f0, f1, f1 + s.CONTEXT} <= set(fr)
    assert all(f0 < f < f1 for f in fr if f not in (f0 - s.CONTEXT, f0 - 1, f0, f1, f1 + 1, f1 + s.CONTEXT))


def test_tile_frames_refuses_no_gap():
    with pytest.raises(AssertionError):
        s.tile_frames(10, 11)

# ============================================================
# VIDEO AND DRAWING
# ============================================================


def test_decode_frames_returns_exact_frames(grey_video: Path, frame_index) -> None:
    """Scattered and repeated requests each decode the frame they name."""
    want = [150, 0, 13, 12, 199, 13]
    got = s.decode_frames(grey_video, want)
    assert sorted(got) == sorted(set(want))
    assert all(frame_index(rgb) == f for f, rgb in got.items())


@settings(max_examples=60, deadline=None)
@given(cx=st.floats(-100, 200), cy=st.floats(-100, 150))
@example(cx=-90.0, cy=-90.0)
def test_draw_tile_marks_only_inside(cx: float, cy: float) -> None:
    """The tile is CROP * SCALE square; a mark at the centre is drawn, one far away is not."""
    rgb = np.zeros((64, 96, 3), np.uint8)
    side = s.CROP * s.SCALE
    plain = s.draw_tile(rgb, (cx, cy), [], "")
    marked = s.draw_tile(rgb, (cx, cy), [(cx, cy, "real"), (cx + 10 ** 4, cy, "other")], "")
    assert plain.shape == marked.shape == (side, side, 3)
    red = (marked[..., 2] == 255) & (marked[..., 1] == 0) & (marked[..., 0] == 0)
    assert red.any() and not ((plain[..., 2] == 255) & (plain[..., 1] == 0)).any()


def test_event_row_one_tile_per_frame_and_absent_label() -> None:
    """A gap row has one tile per tile_frames entry; frames without the track still render."""
    ev = pd.Series({"track": 1, "f0": 40, "f1": 52, "x0": 30.0, "y0": 20.0})
    frames = s.tile_frames(40, 52)
    points = pd.DataFrame({"track": [1] * 3 + [2], "frame": [frames[0], 40, 52, 40],
                           "x": [30.0, 31.0, 35.0, 60.0], "y": [20.0, 21.0, 22.0, 10.0],
                           "kind": ["real", "real", "interp", "real"]})
    imgs = {f: np.full((64, 96, 3), 90, np.uint8) for f in frames}
    tiles = s.event_row(ev, points, imgs)
    assert len(tiles) == len(frames)
    assert all(x.shape == (s.CROP * s.SCALE,) * 2 + (3,) for x in tiles)


def test_write_sheet_size(tmp_path: Path) -> None:
    """Rows of different length are padded to the widest, beside a 300 px label column."""
    import cv2

    side = s.CROP * s.SCALE
    tile = np.zeros((side, side, 3), np.uint8)
    s.write_sheet(tmp_path / "sheet.jpg", [[tile] * 3, [tile]], ["a\nb", "c"])
    img = cv2.imread(str(tmp_path / "sheet.jpg"))
    assert img.shape == (2 * (side + 4), 300 + 3 * (side + 4), 3)
    with pytest.raises(AssertionError):
        s.write_sheet(tmp_path / "bad.jpg", [[tile]], [])


@pytest.mark.parametrize("centre", [(-90.0, -90.0), (300.0, 20.0), (40.0, 500.0)])
def test_regression_D026_draw_tile_centre_off_the_frame(centre) -> None:
    """A centre more than half a crop outside the frame gives an all-padding tile, not a crash."""
    side = s.CROP * s.SCALE
    tile = s.draw_tile(np.full((64, 96, 3), 200, np.uint8), centre, [], "")
    assert tile.shape == (side, side, 3)
    assert (tile[: side - 30] == 40).all()          # padding grey above the label line

