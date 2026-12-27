#!/usr/bin/env python3

"""
Tests for fiddler_crab.tracklets.body_first (the body-first male tracker).

The behavioral cases are those of the frozen legacy/tests/test_body_first_tracklets.py,
run here against the package copy; the property tests are new.

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import copy
from typing import Dict, List, Optional, Sequence

# ----- numerics -----
import numpy as np
import pytest
import yaml

# ----- testing -----
from hypothesis import example, given, settings
from hypothesis import strategies as st

# ----- local modules -----
from fiddler_crab.paths import PROJECT_ROOT
from fiddler_crab.tracklets.body_first import (Frame, Tracker, base_validity, in_image, validity,
                                               water_membership)

# ============================================================
# CONSTANTS
# ============================================================

COORD = st.floats(-50, 1050) | st.just(float("nan"))
CONFIG: Dict = yaml.safe_load((PROJECT_ROOT / "configs/tracking/body_first_v001.yaml").read_text())
SIZE = 1000

# ============================================================
# HELPERS
# ============================================================


def frame(index: int, xs: Sequence[float], shoulder: bool = True,
          scores: Optional[Sequence[float]] = None) -> Frame:
    """Bodies on the line y = 100, Shoulders 20 px below them (or missing)."""
    body = np.array([[x, 100.0] for x in xs], dtype=float).reshape(-1, 2)
    sh = body + [0, 20] if shoulder else np.full_like(body, np.nan)
    n = len(body)
    return Frame(index, body, sh, np.array(scores if scores is not None else [0.9] * n),
                 np.full(n, 0.3 if shoulder else 0.0), np.ones(n, bool), np.full(n, shoulder))


def tracker(video: str = "test") -> Tracker:
    """A tracker on a 1000 x 1000 image with the frozen v001 parameters."""
    return Tracker(video, SIZE, SIZE, copy.deepcopy(CONFIG))


def random_frames(seed: int, n_frames: int, n_crabs: int) -> List[Frame]:
    """Random walkers with dropouts, low scores, missing Shoulders and skipped frames."""
    rng = np.random.default_rng(seed)
    pos = rng.uniform(50, 950, (n_crabs, 2))
    frames, index = [], 0
    for _ in range(n_frames):
        index += 1 + int(rng.random() < 0.05)
        pos += rng.normal(0, 3, pos.shape)
        keep = rng.random(n_crabs) < 0.9
        body = pos[keep] + rng.normal(0, 0.5, (int(keep.sum()), 2))
        n = len(body)
        shoulder = body + rng.normal([0, 20], 4, (n, 2))
        frames.append(Frame(index, body, shoulder, rng.uniform(0.3, 1, n), rng.uniform(0, 1, n),
                            rng.random(n) < 0.97, rng.random(n) < 0.8, observed=bool(rng.random() < 0.98)))
    return frames

# ============================================================
# BEHAVIOR (cases of the frozen suite)
# ============================================================


def test_missing_shoulder_preserves_body_identity() -> None:
    t = tracker()
    first = t.process(frame(0, [30], False))["ids"][0]
    for k in range(1, 10):
        assert t.process(frame(k, [30 + 0.1 * k], k % 2 == 0))["ids"][0] == first
    assert t.finish()[0]["length"] == 10


def test_shuffled_detection_order() -> None:
    t = tracker()
    original = t.process(frame(0, [30, 70]))["ids"]
    np.testing.assert_array_equal(t.process(frame(1, [71, 31]))["ids"], original[::-1])


def test_nearby_but_clearly_distinguishable_neighbors() -> None:
    t = tracker()
    a = t.process(frame(0, [30, 48]))["ids"]
    np.testing.assert_array_equal(a, t.process(frame(1, [31, 49]))["ids"])


def test_equal_alternatives_are_not_forced() -> None:
    t = tracker()
    a = t.process(frame(0, [30, 42]))["ids"]
    b = t.process(frame(1, [36]))
    assert b["ids"][0] not in a
    assert b["incoming_reason"][0] == "ambiguous_cost_margin"


def test_rejected_competitor_still_counts() -> None:
    t = tracker()
    a = t.process(frame(0, [30, 42], scores=[0.9, 0.1]))["ids"][0]
    assert t.process(frame(1, [36]))["ids"][0] != a


def test_far_candidate_is_not_forced() -> None:
    t = tracker()
    a = t.process(frame(0, [30]))["ids"][0]
    assert t.process(frame(1, [80]))["ids"][0] != a


@pytest.mark.parametrize("gap_frame, reason", [(frame(1, []), "empty_frame"), (None, "missing_span")])
def test_empty_or_missing_frame_ends_identity(gap_frame: Optional[Frame], reason: str) -> None:
    t = tracker()
    a = t.process(frame(0, [30]))["ids"][0]
    ended = t.process(gap_frame)["ended"] if gap_frame is not None else t.process(frame(2, [30]))["ended"]
    assert [e["termination_reason"] for e in ended] == [reason]
    assert t.process(frame(3, [30]))["ids"][0] != a


def test_unobserved_frame_is_a_missing_span() -> None:
    t = tracker()
    t.process(frame(0, [30]))
    result = t.process(Frame.empty(1, observed=False))
    assert [e["termination_reason"] for e in result["ended"]] == ["missing_span"]
    assert t.process(frame(2, [30]))["incoming_reason"].tolist() == ["missing_span"]


def test_detection_after_empty_frame_starts_fresh() -> None:
    t = tracker()
    t.process(frame(0, []))
    assert t.process(frame(1, [30]))["incoming_reason"].tolist() == ["after_empty_frame"]


def test_chunk_boundary_is_not_a_gap() -> None:
    t = tracker()
    a = t.process(frame(39, [30]))["ids"][0]
    assert t.process(frame(40, [30]))["ids"][0] == a


def test_low_confidence_and_invalid_bodies_are_not_assigned() -> None:
    assert tracker().process(frame(0, [30], scores=[0.1]))["ids"][0] == -1
    result = tracker().process(frame(0, [np.nan, -10, 1001]))
    np.testing.assert_array_equal(result["ids"], [-1, -1, -1])
    assert result["validity"]["reasons"].tolist() == ["missing_position", "outside_image", "outside_image"]


def test_duplicates_are_not_arbitrarily_resolved() -> None:
    result = tracker().process(frame(0, [30, 33]))
    np.testing.assert_array_equal(result["ids"], [-1, -1])
    assert set(result["validity"]["reasons"]) == {"duplicate_candidate"}


def test_unusable_shoulder_geometry_is_ignored() -> None:
    t = tracker()
    a = t.process(frame(0, [30]))["ids"][0]
    f = frame(1, [31])
    f.shoulder += [400, 400]
    assert t.process(f)["ids"][0] == a


def test_motion_cannot_exceed_cap() -> None:
    t = tracker()
    ids = [t.process(frame(k, [30 + 10 * k]))["ids"][0] for k in range(12)]
    assert len(set(ids)) == 1
    assert t.velocity is not None
    assert float(np.linalg.norm(t.velocity[0])) <= CONFIG["max_velocity_px_per_frame"] + 1e-10


def test_raw_measurements_unchanged() -> None:
    f = frame(0, [30, 70], False)
    before = f.body.copy(), f.shoulder.copy()
    tracker().process(f)
    np.testing.assert_array_equal(f.body, before[0])
    np.testing.assert_array_equal(f.shoulder, before[1])


def test_video_scoped_ids_and_repeated_frame() -> None:
    assert tracker("a").name(1) != tracker("b").name(1)
    t = tracker()
    t.process(frame(0, [30]))
    with pytest.raises(ValueError, match="chronological"):
        t.process(frame(0, [30]))


def test_one_to_one_birth_and_closed_track_does_not_reappear() -> None:
    t = tracker()
    a = t.process(frame(0, [30]))["ids"][0]
    result = t.process(frame(1, [31, 90]))
    assert result["ids"][0] == a and result["ids"][1] != a
    assert result["predecessor_index"].tolist() == [0, -1]
    t.process(frame(2, []))
    assert t.process(frame(3, [32]))["ids"][0] not in (a, result["ids"][1])
    np.testing.assert_array_equal(t.velocity, [[0.0, 0.0]])


def test_tracker_refuses_an_empty_image() -> None:
    with pytest.raises(AssertionError):
        Tracker("v", 0, 10, CONFIG)

# ============================================================
# PROPERTIES
# ============================================================


@settings(max_examples=40, deadline=None)
@given(seed=st.integers(0, 10_000), n_frames=st.integers(1, 30), n_crabs=st.integers(0, 12))
def test_tracklets_are_contiguous_one_to_one_and_complete(seed: int, n_frames: int, n_crabs: int) -> None:
    t = tracker()
    seen: Dict[int, List[int]] = {}
    rows = []
    for f in random_frames(seed, n_frames, n_crabs):
        result = t.process(f)
        ids = result["ids"]
        assert len(set(ids[ids > 0])) == int((ids > 0).sum())
        assert ((ids > 0) == result["validity"]["accepted"]).all()
        for i in ids[ids > 0]:
            seen.setdefault(int(i), []).append(f.index)
        rows += result["ended"]
    rows += t.finish()
    assert sorted(r["tracklet_local_id"] for r in rows) == sorted(seen) == list(range(1, len(seen) + 1))
    for r in rows:
        frames = seen[r["tracklet_local_id"]]
        assert frames == list(range(r["start_frame"], r["end_frame"] + 1)) and r["length"] == len(frames)
    assert not t.active


@settings(max_examples=60, deadline=None)
@given(xy=st.lists(st.tuples(COORD, COORD), max_size=20))
@example(xy=[(0.0, 0.0), (1000.0, 999.0), (float("nan"), 5.0)])
def test_in_image_is_the_half_open_box(xy: List) -> None:
    a = np.array(xy, dtype=float).reshape(-1, 2)
    expected = [bool(np.isfinite(p).all() and 0 <= p[0] < SIZE and 0 <= p[1] < SIZE) for p in a]
    assert in_image(a, SIZE, SIZE).tolist() == expected


@settings(max_examples=40, deadline=None)
@given(seed=st.integers(0, 10_000), n_crabs=st.integers(0, 15))
def test_validity_only_relaxes_linkable(seed: int, n_crabs: int) -> None:
    f = random_frames(seed, 1, n_crabs)[0]
    base, ours = base_validity(f, SIZE, SIZE, CONFIG), validity(f, SIZE, SIZE, CONFIG)
    for key in ("accepted", "reasons", "inside", "duplicate", "shoulder_valid", "geometry_valid"):
        np.testing.assert_array_equal(base[key], ours[key])
    np.testing.assert_array_equal(ours["linkable"], ours["accepted"])
    assert (base["linkable"] <= ours["linkable"]).all()

# ============================================================
# WATER
# ============================================================


SQUARE = [[100, 100], [500, 100], [500, 500], [100, 500]]


def test_water_membership_inside_outside_boundary_and_unknown() -> None:
    xy = np.array([[300, 300], [800, 800], [100, 300], [np.nan, 5], [-1, 5], [495, 300]], float)
    assert water_membership(xy, SIZE, SIZE, SQUARE) == [True, False, True, None, None, True]
    assert water_membership(xy, SIZE, SIZE, SQUARE, uncertainty_px=10) == [True, False, None, None, None, None]
    assert water_membership(xy, SIZE, SIZE, None) == [None] * 6
    assert water_membership(xy, SIZE, SIZE, SQUARE, confirmed=False) == [None] * 6
    assert water_membership(np.empty((0, 2)), SIZE, SIZE, SQUARE) == []


def test_water_membership_refuses_a_degenerate_polygon() -> None:
    with pytest.raises(ValueError, match="Invalid water polygon"):
        water_membership(np.zeros((1, 2)), SIZE, SIZE, [[0, 0], [10, 10], [20, 20]])
