#!/usr/bin/env python3

"""
Tests for fiddler_crab.analysis.durations.

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import subprocess
import sys
from pathlib import Path
from typing import List

# ----- numerics -----
import numpy as np
import pandas as pd

# ----- testing -----
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

# ----- local modules -----
from fiddler_crab.analysis import durations as ptd
from fiddler_crab.paths import PROJECT_ROOT

# ============================================================
# TESTS
# ============================================================

ITEMS = st.lists(st.tuples(st.integers(1, 2000), st.integers(1, 50)),
                 min_size=1, max_size=60)


@settings(max_examples=200, deadline=None)
@given(items=ITEMS, grid=st.lists(st.integers(1, 2100), min_size=1, max_size=20))
def test_weighted_survival_matches_brute_force(items: List, grid: List[int]) -> None:
    """Share of weight with span >= L equals a direct sum, and is monotone in L."""
    span = np.array([s for s, _ in items])
    weight = np.array([w for _, w in items], dtype=float)
    got = ptd.weighted_survival(span, weight, np.array(grid))
    want = np.array([weight[span >= g].sum() / weight.sum() for g in grid])
    assert np.allclose(got, want)
    g_sorted = np.sort(np.array(grid))
    surv = ptd.weighted_survival(span, weight, g_sorted)
    assert np.all(np.diff(surv) <= 1e-12)
    assert ptd.weighted_survival(span, weight, np.array([1]))[0] == 1.0


@settings(max_examples=100, deadline=None)
@given(items=ITEMS)
def test_summary_weighted_median_in_range(items: List) -> None:
    """Weighted median lies between the shortest and longest span."""
    d = pd.DataFrame({"span": [s for s, _ in items], "weight": [w for _, w in items]})
    row = ptd.summarize("p", "before", d)
    assert d["span"].min() <= row["weighted_median_span"] <= d["span"].max()
    assert row["n_tracks"] == len(d) and row["detections"] == d["weight"].sum()


def test_spans_from_observations(tmp_path: Path) -> None:
    """Span is last minus first frame plus one; untracked rows are ignored."""
    obs = pd.DataFrame({"tracklet_id": ["a", "a", "a", "b", None],
                        "frame": [10, 11, 14, 3, 7]})
    path = tmp_path / "obs.parquet"
    obs.to_parquet(path)
    d = ptd.spans_from_observations(path).sort_values("span").reset_index(drop=True)
    assert d["span"].tolist() == [1, 5]
    assert d["weight"].tolist() == [1, 3]


@pytest.mark.data(*[str(v) for p in ptd.PANELS for v in p.values()
                    if isinstance(v, str) and "/" in v])
def test_regression_D024_default_root_is_the_repository(tmp_path: Path) -> None:
    """Without --root the figure reads the repository's data, from any working directory."""
    out = tmp_path / "durations"
    done = subprocess.run([sys.executable, "-m", "fiddler_crab", "analyze", "durations",
                           "--out", str(out), "--dpi", "40"],
                          cwd=tmp_path, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    summary = pd.read_csv(out.with_suffix(".csv"))
    assert len(summary) == 8, summary            # 3 panels: 2 series + 2 x 3 series
    assert (PROJECT_ROOT / "pyproject.toml").is_file()


def test_spans_from_trajectories_and_pilot(tmp_path: Path) -> None:
    """Trajectory spans come from start/end; a pilot track spans all its runs."""
    pd.DataFrame({"start_frame": [0, 10], "end_frame": [4, 10], "n_observed": [5, 1]}).to_parquet(
        tmp_path / "traj.parquet")
    t = ptd.spans_from_trajectories(tmp_path / "traj.parquet")
    assert t["span"].tolist() == [5, 1] and t["weight"].tolist() == [5, 1]
    pd.DataFrame({"track": [7, 7, 8], "start": [0, 10, 3], "end": [4, 19, 3],
                  "n_frames": [5, 10, 1]}).to_csv(tmp_path / "tl.csv", index=False)
    p = ptd.spans_from_pilot(tmp_path / "tl.csv").sort_values("span").reset_index(drop=True)
    assert p["span"].tolist() == [1, 20] and p["weight"].tolist() == [1, 15]


def write_panel(root: Path, after_weight: int) -> dict:
    """A panel's three inputs under ``root``; ``after_weight`` sets the detections after."""
    pd.DataFrame({"tracklet_id": ["a", "a", "b"], "frame": [0, 1, 5]}).to_parquet(root / "obs.parquet")
    pd.DataFrame({"start_frame": [0], "end_frame": [5], "n_observed": [after_weight]}).to_parquet(
        root / "traj.parquet")
    pd.DataFrame({"track": [1], "start": [0], "end": [5], "n_frames": [3]}).to_csv(root / "tl.csv", index=False)
    return {"title": "t", "before": "obs.parquet", "after": "traj.parquet", "pilot": "tl.csv"}


def test_load_panel_conserves_detections(tmp_path: Path) -> None:
    """Bridging must keep every observed detection; a mismatch is refused."""
    panel = write_panel(tmp_path, after_weight=3)
    series = ptd.load_panel(tmp_path, panel)
    assert set(series) == {"before", "after", "pilot"}
    write_panel(tmp_path, after_weight=4)
    with pytest.raises(AssertionError, match="detections"):
        ptd.load_panel(tmp_path, panel)


def test_draw_writes_the_figure(tmp_path: Path) -> None:
    """Two panels render to one PNG at the requested resolution."""
    import matplotlib.image as mpimg

    series = ptd.load_panel(tmp_path, write_panel(tmp_path, after_weight=3))
    out = tmp_path / "fig.png"
    ptd.draw([("A", series), ("B", {k: v for k, v in series.items() if k != "pilot"})], 50.0, out, 30)
    img = mpimg.imread(out)
    assert img.ndim == 3 and img.shape[0] > 100 and img.shape[1] > img.shape[0]

