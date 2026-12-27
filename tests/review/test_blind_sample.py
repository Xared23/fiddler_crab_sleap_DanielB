#!/usr/bin/env python3

"""
Tests for scripts/female_blind_sample.py (strata, blinding, tile plans, drawing; no video).

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import sys
from pathlib import Path

# ----- numerics -----
import numpy as np
import pandas as pd

# ----- testing -----
from hypothesis import given, settings
from hypothesis import strategies as st

# ----- local modules -----
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import female_blind_sample as b  # noqa: E402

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
