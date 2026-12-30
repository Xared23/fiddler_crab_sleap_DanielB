#!/usr/bin/env python3

"""
Golden equivalence of fiddler_crab.predict.v008 with the frozen v008 runner.

``legacy/scripts/v008_pilot_runner.py`` is sha256-pinned and stays
byte-identical. Its array, chunk and table functions and the package copies
get the same inputs (faked sleap-nn outputs, chunk folders, the committed
female fixture chunks) and must return equal arrays and tables.

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import tempfile
from pathlib import Path
from types import ModuleType
from typing import Dict, Iterator

# ----- numerics -----
import numpy as np
import pandas as pd
import pytest

# ----- testing -----
from frozen import frozen_module
from hypothesis import given, settings
from hypothesis import strategies as st
from test_v008 import _write_chunk, arrays, fake_batch

# ----- local modules -----
from fiddler_crab.paths import PROJECT_ROOT
from fiddler_crab.predict import v008 as new

# ============================================================
# CONSTANTS
# ============================================================

pytestmark = pytest.mark.golden
FIXTURE = PROJECT_ROOT / "tests/fixtures/female_cam2_3_20400_20600/predict_chunks"

# ============================================================
# FIXTURES
# ============================================================


@pytest.fixture(scope="module")
def old() -> Iterator[ModuleType]:
    """The frozen ``v008_pilot_runner``."""
    with frozen_module("v008_pilot_runner.py") as module:
        yield module


def same_arrays(a: Dict[str, np.ndarray], b: Dict[str, np.ndarray]) -> bool:
    """Same keys, dtypes, shapes and values (NaN equal to NaN)."""
    return a.keys() == b.keys() and all(
        a[k].dtype == b[k].dtype and np.array_equal(a[k], b[k], equal_nan=a[k].dtype.kind == "f") for k in a)

# ============================================================
# TESTS
# ============================================================


def test_constants_match_frozen(old: ModuleType) -> None:
    assert (new.CHUNK, new.KEYFRAME, new.NODES, new.ARRAY_KEYS, new.EXIT_REQUEUE) == \
        (old.CHUNK, old.KEYFRAME, old.NODES, old.ARRAY_KEYS, old.EXIT_REQUEUE)
    assert new.MODELS.relative_to(PROJECT_ROOT) == Path("models/v008")


@settings(max_examples=40, deadline=None)
@given(b=st.integers(1, 3), i=st.integers(0, 6), n_nodes=st.sampled_from([1, 5]), seed=st.integers(0, 10_000))
def test_outputs_to_arrays_matches_frozen(old: ModuleType, b: int, i: int, n_nodes: int, seed: int) -> None:
    valid = np.random.default_rng(seed).random((b, i)) < 0.7
    batches = [fake_batch(list(range(k * b, (k + 1) * b)), valid, n_nodes, seed + k) for k in range(2)]
    ours, theirs = new.outputs_to_arrays(batches, n_nodes), old.outputs_to_arrays(batches, n_nodes)
    assert same_arrays(ours, theirs)
    assert len(ours["frames_done"]) == 2 * b


@settings(max_examples=40, deadline=None)
@given(n=st.integers(0, 50), seed=st.integers(0, 10_000), thr=st.floats(0.05, 1.0))
def test_tables_match_frozen(old: ModuleType, n: int, seed: int, thr: float) -> None:
    pd.testing.assert_frame_equal(new.male_table(arrays(n, 5, seed)), old.male_table(arrays(n, 5, seed)))
    female = arrays(n, 1, seed)
    pd.testing.assert_frame_equal(new.female_baseline_table(female, thr), old.female_baseline_table(female, thr))


@settings(max_examples=15, deadline=None)
@given(n_chunks=st.integers(1, 3), tail=st.integers(1, 40), seed=st.integers(0, 1000))
def test_load_chunks_matches_frozen(old: ModuleType, n_chunks: int, tail: int, seed: int) -> None:
    start = 1200
    stop = start + (n_chunks - 1) * new.CHUNK + tail
    assert new.chunk_starts(start, stop) == old.chunk_starts(start, stop)
    with tempfile.TemporaryDirectory() as d:
        for k, s in enumerate(new.chunk_starts(start, stop)):
            _write_chunk(Path(d), s, list(range(s, min(s + new.CHUNK, stop))), seed + k)
        assert same_arrays(new.load_chunks(Path(d), start, stop), old.load_chunks(Path(d), start, stop))


def test_fixture_chunks_give_the_frozen_tables(old: ModuleType) -> None:
    ours, theirs = new.load_chunks(FIXTURE, 20400, 20600), old.load_chunks(FIXTURE, 20400, 20600)
    assert same_arrays(ours, theirs) and len(ours["frame"]) > 0
    pd.testing.assert_frame_equal(new.female_baseline_table(ours), old.female_baseline_table(theirs))


def test_json_receipts_match_frozen(old: ModuleType, tmp_path: Path) -> None:
    value = {"video": "Crab_Cam_2_3", "start": 0, "n": np.float32(0.5), "nested": [1, {"a": None}]}
    new.write_json(tmp_path / "new.json", value)
    old._atomic_json(tmp_path / "old.json", value)
    assert (tmp_path / "new.json").read_bytes() == (tmp_path / "old.json").read_bytes()
