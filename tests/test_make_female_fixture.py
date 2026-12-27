#!/usr/bin/env python3

"""
Tests for tools/make_female_fixture.py (the 200-frame female pilot slice).

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import gzip
import tempfile
from pathlib import Path
from typing import List, Tuple

# ----- numerics -----
import numpy as np
import pandas as pd

# ----- testing -----
from hypothesis import example, given, settings
from hypothesis import strategies as st

# ----- local modules -----
import make_female_fixture as mf
from fiddler_crab.paths import PROJECT_ROOT

# ============================================================
# CONSTANTS
# ============================================================

FIXTURE = PROJECT_ROOT / "tests/fixtures/female_cam2_3_20400_20600"
POINTS = st.lists(st.tuples(st.integers(0, 9), st.integers(0, 120),
                            st.floats(-1e4, 1e4, allow_nan=False)), min_size=1, max_size=60)

# ============================================================
# HELPERS
# ============================================================


def write_points(path: Path, rows: List[Tuple[int, int, float]]) -> List[str]:
    """A track_points.csv.gz with ``rows``; returns its data lines."""
    lines = [f"{t},{f},{x!r},0.5,0.25,real\n" for t, f, x in rows]
    with gzip.open(path, "wt") as out:
        out.write("track,frame,x,y,score,kind\n" + "".join(lines))
    return lines

# ============================================================
# TESTS
# ============================================================


@settings(max_examples=60, deadline=None)
@given(rows=POINTS, f0=st.integers(0, 100), width=st.integers(1, 40))
@example(rows=[(3, 10, 1.0), (3, 11, 0.1 + 0.2)], f0=11, width=1)
def test_cut_points_keeps_exactly_the_window(rows, f0: int, width: int) -> None:
    """Output lines are the input lines with frame in [f0, f1), byte for byte, in order."""
    f1 = f0 + width
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "in.csv.gz", Path(tmp) / "out.csv.gz"
        lines = write_points(src, rows)
        want = [line for line, (_, f, _) in zip(lines, rows) if f0 <= f < f1]
        if not want:
            return
        tracks = mf.cut_points(src, dst, f0, f1)
        with gzip.open(dst, "rt") as back:
            assert back.readline().startswith("track,frame,")
            assert back.readlines() == want
        assert tracks == {t for t, f, _ in rows if f0 <= f < f1}


def test_gzip_output_is_reproducible(tmp_path: Path) -> None:
    """Two cuts of the same input are byte-identical (fixed gzip mtime)."""
    src = tmp_path / "in.csv.gz"
    write_points(src, [(1, 5, 2.5), (2, 6, 3.5)])
    a, b = tmp_path / "a.csv.gz", tmp_path / "b.csv.gz"
    assert mf.cut_points(src, a, 0, 10) == mf.cut_points(src, b, 0, 10) == {1, 2}
    assert a.read_bytes() == b.read_bytes()


def test_copy_chunk_keeps_every_array(tmp_path: Path) -> None:
    """A re-saved chunk has the same keys and bit-identical arrays, NaN included."""
    rng = np.random.default_rng(0)
    arrays = {"frame": np.arange(7, dtype=np.int64), "kp": rng.normal(size=(7, 1, 2)).astype(np.float32),
              "cv": np.array([np.nan, 0.5, 1, 2, 3, 4, 5], dtype=np.float32)}
    np.savez(tmp_path / "src.npz", **arrays)
    mf.copy_chunk(tmp_path / "src.npz", tmp_path / "dst.npz")
    with np.load(tmp_path / "dst.npz") as z:
        assert sorted(z.files) == sorted(arrays)
        assert all(mf.same_bits(z[k], v) for k, v in arrays.items())


def test_committed_fixture_is_consistent() -> None:
    """Every point is in the window; tracks.csv lists exactly the tracks with points."""
    pts = pd.read_csv(FIXTURE / "track_points.csv.gz")
    tracks = pd.read_csv(FIXTURE / "tracks.csv")
    assert pts["frame"].between(20400, 20599).all()
    assert set(tracks["track"]) == set(pts["track"])
    chunks = sorted(p.name for p in (FIXTURE / "predict_chunks").glob("*.npz"))
    assert chunks == [f"{s:06d}.npz" for s in range(20400, 20600, mf.CHUNK)]
    assert sum(p.stat().st_size for p in FIXTURE.rglob("*") if p.is_file()) < 3 * 2 ** 20


@given(values=st.lists(st.floats(width=32, allow_nan=True), min_size=1, max_size=20))
@example(values=[float("nan")])
def test_same_bits_is_bitwise(values: List[float]) -> None:
    """An array equals its own copy bit for bit; flipping one bit breaks it."""
    a = np.array(values, dtype=np.float32)
    assert mf.same_bits(a, a.copy())
    b = a.copy()
    b.view(np.uint32)[0] ^= 1
    assert not mf.same_bits(a, b)
    assert not mf.same_bits(a, a.astype(np.float64))
