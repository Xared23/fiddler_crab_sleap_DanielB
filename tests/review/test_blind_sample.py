#!/usr/bin/env python3

"""
Tests for fiddler_crab.review.blind_sample (strata, blinding, tile plans, drawing; no video).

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

# ----- testing -----
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

# ----- local modules -----
from fiddler_crab.review import blind_sample as b

# ============================================================
# HELPERS
# ============================================================


def tracks_table(n: int, seed: int, n_frames: int = 28800) -> pd.DataFrame:
    """Random pilot-like tracks with exclusive flags (the pilot's cascade)."""
    rng = np.random.default_rng(seed)
    kind = rng.choice(["flicker", "male_overlap", "motionless", "weak", "none"], size=n)
    t = pd.DataFrame({"track": np.arange(n), "start": rng.integers(0, n_frames, n)})
    for c in b.FLAG_COLUMNS:
        t[c] = kind == c
    return t


# ============================================================
# SAMPLING
# ============================================================


@given(n=st.integers(1, 300), seed=st.integers(0, 10_000))
def test_groups_are_exclusive_and_drop_flicker(n, seed):
    t = tracks_table(n, seed)
    grp = b.track_group(t)
    assert grp[t["flicker"]].isna().all()
    for name in ("male_overlap", "motionless", "weak"):
        assert (grp[t[name] & ~t["flicker"]] == name).all()
    assert (grp[~t[list(b.FLAG_COLUMNS)].any(axis=1)] == "unflagged").all()


@settings(max_examples=60, deadline=None)
@given(n=st.integers(1, 600), per=st.integers(1, 30), bins=st.integers(1, 6), seed=st.integers(0, 10_000))
def test_sample_sizes_and_no_repeats(n, per, bins, seed):
    t = tracks_table(n, seed)
    s = b.stratified_sample(t, per, bins, 28800, np.random.default_rng(seed))
    grp = b.track_group(t)
    for name in b.GROUPS:
        assert (s["group"] == name).sum() == min(per, int((grp == name).sum()))
    assert s["track"].is_unique and not s["flicker"].any()
    s2 = b.stratified_sample(t, per, bins, 28800, np.random.default_rng(seed))
    assert list(s2["track"]) == list(s["track"])


def test_sample_fills_every_time_bin_when_it_can():
    t = tracks_table(5000, 1)
    s = b.stratified_sample(t, 50, 5, 28800, np.random.default_rng(0))
    counts = s.groupby(["group", "time_bin"]).size()
    assert (counts == 10).all() and len(counts) == 4 * 5


@given(n=st.integers(1, 2000), seed=st.integers(0, 10_000))
def test_blind_ids_are_a_shuffled_numbering(n, seed):
    ids = b.blind_ids(n, np.random.default_rng(seed))
    width = max(3, len(str(n)))
    assert sorted(ids) == [f"B{i:0{width}d}" for i in range(1, n + 1)]


def test_label_sheet_has_no_key_columns():
    assert not {"group", "track", "camera", "time_bin", "motionless", "male_overlap"} & set(b.LABEL_COLUMNS)

# ============================================================
# TILE PLAN
# ============================================================


@given(frames=st.sets(st.integers(0, 28799), min_size=1, max_size=200).map(sorted))
def test_tile_plan_brackets_the_track_inside_the_video(frames):
    real = pd.DataFrame({"frame": frames, "x": np.arange(len(frames), dtype=float), "y": 1.0})
    plan = b.tile_plan(real, 28800)
    f = [p[0] for p in plan]
    assert plan[0][3] == "before" and plan[-1][3] == "after"
    assert f == sorted(f) and all(0 <= x < 28800 for x in f)
    assert set(f[1:-1]) <= set(frames) and 1 <= len(f) - 2 <= b.N_TRACK_TILES
    assert f[1] == frames[0] and f[-2] == frames[-1]

# ============================================================
# DRAWING
# ============================================================


@given(cx=st.floats(-100, 400), cy=st.floats(-100, 300), size=st.integers(1, 64))
def test_crop_matches_a_padded_slice(cx, cy, size):
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 255, (200, 300, 3), dtype=np.uint8)
    c = b.crop(rgb, (cx, cy), size)
    pad = np.full((200 + 2 * 600, 300 + 2 * 600, 3), 40, np.uint8)
    pad[600:800, 600:900] = rgb
    x0, y0 = int(round(cx)) - size // 2 + 600, int(round(cy)) - size // 2 + 600
    assert np.array_equal(c, pad[y0:y0 + size, x0:x0 + size])


def test_strip_writes_a_jpeg(tmp_path):
    rgb = np.random.default_rng(0).integers(0, 255, (600, 800, 3), dtype=np.uint8)
    tiles = [b.wide_tile(rgb, (400, 300))] + [b.track_tile(rgb, (100 * i, 300), f"t={i}") for i in range(10)]
    b.write_strip(tmp_path / "B001.jpg", tiles, "B001")
    import cv2
    img = cv2.imread(str(tmp_path / "B001.jpg"))
    side = b.CROP * b.SCALE
    assert img.shape == (36 + 2 * (side + 4), b.COLS * (side + 4), 3)

# ============================================================
# DRAWING AND VIDEO
# ============================================================

FRAME = np.arange(64 * 96 * 3, dtype=np.uint32).reshape(64, 96, 3).astype(np.uint8)


@settings(max_examples=150, deadline=None)
@given(cx=st.floats(-200, 300), cy=st.floats(-200, 300), size=st.integers(1, 160))
@example(cx=-500.0, cy=-500.0, size=8)          # entirely outside the frame
@example(cx=48.0, cy=32.0, size=128)            # larger than the frame
def test_crop_copies_inside_and_pads_outside(cx: float, cy: float, size: int) -> None:
    """Every crop pixel is the frame pixel at the same place, or padding (40) off the frame."""
    c = b.crop(FRAME, (cx, cy), size)
    assert c.shape == (size, size, 3) and c.dtype == np.uint8
    x0, y0 = int(round(cx)) - size // 2, int(round(cy)) - size // 2
    ys, xs = np.mgrid[y0:y0 + size, x0:x0 + size]
    inside = (xs >= 0) & (xs < FRAME.shape[1]) & (ys >= 0) & (ys < FRAME.shape[0])
    assert (c[~inside] == 40).all()
    assert np.array_equal(c[inside], FRAME[ys[inside], xs[inside]])


def test_tiles_are_display_size_bgr() -> None:
    """Track and context tiles are CROP * SCALE square; the context tile outlines the crop."""
    side = b.CROP * b.SCALE
    track, wide = b.track_tile(FRAME, (48.0, 32.0), "t=1.0 s"), b.wide_tile(FRAME, (48.0, 32.0))
    assert track.shape == wide.shape == (side, side, 3)
    half = b.CROP * side // b.WIDE // 2
    assert tuple(wide[side // 2 - half, side // 2]) == (0, 255, 255)     # yellow outline (BGR)


def test_write_strip_lays_tiles_in_rows(tmp_path: Path) -> None:
    """Seven tiles make two rows of COLS under a header; the JPEG has that size."""
    import cv2

    side = b.CROP * b.SCALE
    path = tmp_path / "strip.jpg"
    b.write_strip(path, [b.track_tile(FRAME, (10.0, 10.0), str(i)) for i in range(b.COLS + 1)], "B001")
    img = cv2.imread(str(path))
    assert img.shape == (36 + 2 * (side + 4), b.COLS * (side + 4), 3)
    with pytest.raises(AssertionError):
        b.write_strip(path, [], "empty")


@pytest.mark.parametrize("frames", [[0, 1, 2], [5, 150, 151], [3, 40, 199]])
def test_iter_frames_returns_the_requested_frames(grey_video: Path, frame_index, frames) -> None:
    """Decoded frame f shows f, across short steps and long seeks alike."""
    got = list(b.iter_frames(grey_video, frames))
    assert [f for f, _ in got] == frames
    assert [frame_index(rgb) for _, rgb in got] == frames


def test_render_camera_writes_one_strip_per_item(grey_video: Path, tmp_path: Path) -> None:
    """Each item gets a context tile plus one tile per planned frame, in one JPEG."""
    items = pd.DataFrame({"item_id": ["B001", "B002"], "duration_s": [1.5, 2.0]})
    plans = {"B001": [(10, 40.0, 30.0, "a"), (20, 41.0, 31.0, "b")],
             "B002": [(20, 10.0, 10.0, "c"), (180, 12.0, 12.0, "d"), (181, 12.0, 12.0, "e")]}
    wide = {"B001": (15, 40.0, 30.0), "B002": (100, 11.0, 11.0)}
    b.render_camera(grey_video, items, plans, wide, tmp_path)
    assert sorted(p.name for p in tmp_path.glob("*.jpg")) == ["B001.jpg", "B002.jpg"]
    with pytest.raises(AssertionError):
        b.render_camera(grey_video, items, {"B001": plans["B001"], "B002": []},
                        {"B001": wide["B001"], "B002": (5, 1.0, 1.0)}, tmp_path / "x")

