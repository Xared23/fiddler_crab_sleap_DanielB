#!/usr/bin/env python3

"""
Tests for scripts/plot_tracklet_durations.py.

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import sys
from pathlib import Path
from typing import List

# ----- numerics -----
import numpy as np
import pandas as pd

# ----- testing -----
from hypothesis import given, settings
from hypothesis import strategies as st

# ----- local modules -----
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import plot_tracklet_durations as ptd  # noqa: E402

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
