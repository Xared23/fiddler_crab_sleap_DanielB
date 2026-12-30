#!/usr/bin/env python3

"""
Golden equivalence of fiddler_crab.tracklets.body_first with the frozen tracker.

``legacy/scripts/body_first_tracklets.py`` and ``legacy_dataset/tracklets.py``
are sha256-pinned and stay byte-identical; the package carries a copy. Both
are fed the same random frame sequences and every per-frame result (ids,
validity, reasons, predecessors, ended tracklets, link details) and every
final tracklet row must be equal.

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import copy
from types import ModuleType
from typing import Any, Dict, Iterator, List, Tuple

# ----- numerics -----
import numpy as np
import pytest

# ----- testing -----
from frozen import frozen_module
from hypothesis import example, given, settings
from hypothesis import strategies as st
from test_body_first import CONFIG, SIZE, SQUARE, random_frames

# ----- local modules -----
from fiddler_crab.tracklets import body_first as new

# ============================================================
# CONSTANTS
# ============================================================

pytestmark = pytest.mark.golden

# ============================================================
# FIXTURES
# ============================================================


@pytest.fixture(scope="module")
def old() -> Iterator[Tuple[ModuleType, ModuleType]]:
    """The frozen ``body_first_tracklets`` and the ``legacy_dataset.tracklets`` it imports."""
    with frozen_module("body_first_tracklets.py") as bf, frozen_module("legacy_dataset/tracklets.py") as lt:
        yield bf, lt

# ============================================================
# HELPERS
# ============================================================


def same(a: Any, b: Any) -> bool:
    """Deep equality for nested dicts, lists and arrays (NaN equal to NaN)."""
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return isinstance(b, (list, tuple)) and len(a) == len(b) and all(map(same, a, b))
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and a.dtype == b.dtype and a.shape == b.shape and \
            bool(np.all((a == b) | (_nan(a) & _nan(b))))
    return bool(a == b or (a != a and b != b))


def _nan(a: np.ndarray) -> np.ndarray:
    return np.isnan(a) if a.dtype.kind == "f" else np.zeros(a.shape, bool)


def run(module: ModuleType, frame_type: type, frames: List[new.Frame]) -> List[Dict]:
    """Every per-frame result, then the final rows, of one tracker module."""
    t = module.Tracker("Crab_Cam_2_2", SIZE, SIZE, copy.deepcopy(CONFIG))
    out = [t.process(frame_type(**vars(f))) for f in frames]
    return out + [{"finish": t.finish()}]

# ============================================================
# TESTS
# ============================================================


@settings(max_examples=60, deadline=None)
@given(seed=st.integers(0, 100_000), n_frames=st.integers(1, 40), n_crabs=st.integers(0, 25))
@example(seed=0, n_frames=40, n_crabs=25)
def test_tracker_matches_frozen(old: Tuple[ModuleType, ModuleType], seed: int, n_frames: int,
                                n_crabs: int) -> None:
    bf, _ = old
    frames = random_frames(seed, n_frames, n_crabs)
    ours, theirs = run(new, new.Frame, frames), run(bf, bf.Frame, frames)
    assert len(ours) == len(theirs) == n_frames + 1
    assert same(ours, theirs)


@settings(max_examples=60, deadline=None)
@given(seed=st.integers(0, 100_000), n_crabs=st.integers(0, 30))
def test_validity_matches_frozen(old: Tuple[ModuleType, ModuleType], seed: int, n_crabs: int) -> None:
    bf, lt = old
    f = random_frames(seed, 1, n_crabs)[0]
    assert same(new.base_validity(f, SIZE, SIZE, CONFIG), lt.validity(lt.Frame(**vars(f)), SIZE, SIZE, CONFIG))
    assert same(new.validity(f, SIZE, SIZE, CONFIG), bf.validity(bf.Frame(**vars(f)), SIZE, SIZE, CONFIG))


@settings(max_examples=60, deadline=None)
@given(xy=st.lists(st.tuples(st.floats(-50, 1050), st.floats(-50, 1050)), max_size=30),
       uncertainty=st.sampled_from([0.0, 2.5, 25.0]))
@example(xy=[(100.0, 100.0), (500.0, 300.0)], uncertainty=0.0)
def test_water_membership_matches_frozen(old: Tuple[ModuleType, ModuleType], xy: List,
                                         uncertainty: float) -> None:
    _, lt = old
    a = np.array(xy, dtype=float).reshape(-1, 2)
    ours = new.water_membership(a, SIZE, SIZE, SQUARE, uncertainty_px=uncertainty)
    assert ours == lt.water_membership(a, SIZE, SIZE, SQUARE, uncertainty_px=uncertainty)
    assert len(ours) == len(a)
