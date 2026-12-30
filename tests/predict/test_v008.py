#!/usr/bin/env python3

"""
Tests for fiddler_crab.predict.v008 and tracklets.female_pilot (no GPU: sleap-nn outputs are faked).

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List

# ----- numerics -----
import numpy as np
import pytest

# ----- testing -----
from hypothesis import example, given, settings
from hypothesis import strategies as st

# ----- local modules -----
from fiddler_crab.paths import PROJECT_ROOT as ROOT
from fiddler_crab.predict import v008 as r
from fiddler_crab.tracklets import female_pilot as fp

# ============================================================
# HELPERS
# ============================================================


class FakeOutputs:
    """Stand-in for sleap-nn ``Outputs``: ``slim()`` and ``numpy()`` only."""

    def __init__(self, d: Dict[str, np.ndarray]) -> None:
        self.d = d

    def slim(self) -> "FakeOutputs":
        return self

    def numpy(self) -> Dict[str, np.ndarray]:
        return self.d


def fake_batch(frames: List[int], valid: np.ndarray, n_nodes: int, seed: int) -> FakeOutputs:
    """A batch with random values and NaN padding where ``valid`` is False."""
    rng = np.random.default_rng(seed)
    b, i = valid.shape
    d = {"pred_keypoints": rng.uniform(0, 7680, (b, i, n_nodes, 2)),
         "pred_peak_values": rng.uniform(0, 1, (b, i, n_nodes)),
         "pred_centroids": rng.uniform(0, 4320, (b, i, 2)),
         "pred_centroid_values": rng.uniform(0.05, 1, (b, i)),
         "instance_scores": rng.uniform(0.05, 1, (b, i)),
         "instance_valid": valid, "frame_indices": np.asarray(frames)}
    for k in ("pred_keypoints", "pred_peak_values", "pred_centroids", "pred_centroid_values", "instance_scores"):
        d[k][~valid] = np.nan
    return FakeOutputs(d)


def arrays(n: int, n_nodes: int, seed: int) -> Dict[str, np.ndarray]:
    """Random chunk arrays with ``n`` rows."""
    rng = np.random.default_rng(seed)
    return {"frame": np.sort(rng.integers(0, 40, n)), "slot": np.arange(n),
            "kp": rng.uniform(0, 100, (n, n_nodes, 2)).astype(np.float32),
            "kp_scores": rng.uniform(0, 1, (n, n_nodes)).astype(np.float32),
            "cen": rng.uniform(0, 100, (n, 2)).astype(np.float32),
            "cv": rng.uniform(0.05, 1, n).astype(np.float32),
            "instance_score": rng.uniform(0.05, 1, n).astype(np.float32)}

# ============================================================
# outputs_to_arrays
# ============================================================


@settings(max_examples=60, deadline=None)
@given(b=st.integers(1, 3), i=st.integers(0, 6), n_nodes=st.sampled_from([1, 5]),
       seed=st.integers(0, 10_000), first=st.integers(0, 28_000))
def test_outputs_to_arrays_keeps_exactly_the_valid_slots(b, i, n_nodes, seed, first):
    valid = np.random.default_rng(seed).random((b, i)) < 0.7
    out = fake_batch(list(range(first, first + b)), valid, n_nodes, seed)
    arr = r.outputs_to_arrays([out], n_nodes)
    assert arr["frames_done"].tolist() == list(range(first, first + b))
    assert len(arr["frame"]) == int(valid.sum())
    # oracle: an explicit double loop over (frame, slot)
    rows = [(first + bb, s) for bb in range(b) for s in range(i) if valid[bb, s]]
    assert list(zip(arr["frame"].tolist(), arr["slot"].tolist())) == rows
    for k, (bb, s) in enumerate((bb, s) for bb in range(b) for s in range(i) if valid[bb, s]):
        np.testing.assert_allclose(arr["kp"][k], out.d["pred_keypoints"][bb, s], rtol=1e-6)
        assert arr["cv"][k] == np.float32(out.d["pred_centroid_values"][bb, s])
    assert arr["kp"].shape == (len(rows), n_nodes, 2) and arr["kp_scores"].shape == (len(rows), n_nodes)


def test_outputs_to_arrays_empty_frame_has_typed_empty_arrays():
    arr = r.outputs_to_arrays([fake_batch([7], np.zeros((1, 0), bool), 1, 0)], 1)
    assert arr["frames_done"].tolist() == [7]
    assert arr["kp"].shape == (0, 1, 2) and arr["frame"].dtype == np.int64


def test_outputs_to_arrays_refuses_wrong_node_count():
    with pytest.raises(AssertionError):
        r.outputs_to_arrays([fake_batch([0], np.ones((1, 2), bool), 5, 0)], 1)

# ============================================================
# TABLES
# ============================================================


@settings(max_examples=80, deadline=None)
@given(n=st.integers(0, 50), seed=st.integers(0, 10_000), lo=st.floats(0.05, 0.5), hi=st.floats(0.5, 1.0))
@example(n=1, seed=0, lo=0.2, hi=0.2)
def test_female_baseline_is_the_scored_subset_and_nests(n, seed, lo, hi):
    a = arrays(n, 1, seed)
    t_lo, t_hi = r.female_baseline_table(a, lo), r.female_baseline_table(a, hi)
    assert len(t_lo) == int((a["cv"] >= lo).sum())
    assert (t_lo["instance_score"].values == a["instance_score"][a["cv"] >= lo]).all()
    # FBody is blanked exactly where its own peak value is below the threshold
    blank = a["kp_scores"][a["cv"] >= lo, 0] < lo
    assert (t_lo["FBody_x"].isna().values == blank).all()
    assert len(t_hi) <= len(t_lo) and t_lo["track_id"].isna().all()


def test_female_baseline_example():
    a = arrays(3, 1, 0)
    a["cv"][:] = [0.1, 0.2, 0.9]
    a["kp_scores"][:, 0] = [0.9, 0.1, 0.9]
    t = r.female_baseline_table(a)
    assert len(t) == 2 and np.isnan(t["FBody_x"].iloc[0]) and np.isfinite(t["FBody_x"].iloc[1])


@settings(max_examples=30, deadline=None)
@given(n=st.integers(0, 30), seed=st.integers(0, 10_000))
def test_male_table_maps_shell_and_claw(n, seed):
    a = arrays(n, 5, seed)
    t = r.male_table(a)
    np.testing.assert_array_equal(t["Shell_x"].values, a["kp"][:, 0, 0])
    np.testing.assert_array_equal(t["Claw_y"].values, a["kp"][:, 3, 1])
    np.testing.assert_array_equal(t["Claw_score"].values, a["kp_scores"][:, 3])


def test_tables_refuse_the_wrong_sex():
    with pytest.raises(AssertionError):
        r.male_table(arrays(2, 1, 0))
    with pytest.raises(AssertionError):
        r.female_baseline_table(arrays(2, 5, 0))

# ============================================================
# CHUNKS AND WINDOWS
# ============================================================


def _write_chunk(folder: Path, s: int, frames: List[int], seed: int) -> None:
    valid = np.random.default_rng(seed).random((len(frames), 4)) < 0.6
    arr = r.outputs_to_arrays([fake_batch(frames, valid, 1, seed)], 1)
    np.savez(folder / f"{s:06d}.npz", **arr)


@settings(max_examples=20, deadline=None)
@given(n_chunks=st.integers(1, 4), tail=st.integers(1, 40), seed=st.integers(0, 1000))
def test_load_chunks_round_trip(n_chunks, tail, seed):
    start = 20400
    stop = start + (n_chunks - 1) * r.CHUNK + tail
    with tempfile.TemporaryDirectory() as d:
        folder = Path(d)
        for k, s in enumerate(r.chunk_starts(start, stop)):
            _write_chunk(folder, s, list(range(s, min(s + r.CHUNK, stop))), seed + k)
        arr = r.load_chunks(folder, start, stop)
        assert set(arr) == set(r.ARRAY_KEYS)
        assert ((arr["frame"] >= start) & (arr["frame"] < stop)).all()
        assert (np.diff(arr["frame"]) >= 0).all()


def test_load_chunks_refuses_a_missing_chunk():
    with tempfile.TemporaryDirectory() as d:
        _write_chunk(Path(d), 0, list(range(40)), 0)
        with pytest.raises(AssertionError, match="missing"):
            r.load_chunks(Path(d), 0, 80)


@given(start=st.integers(0, 28_799), length=st.integers(1, 2_000))
def test_check_window_accepts_only_keyframe_starts_inside_the_video(start, length):
    stop = min(start + length, 28_800)
    ok = start % r.KEYFRAME == 0 and start < stop
    if ok:
        r.check_window(start, stop, 28_800)
    else:
        with pytest.raises(AssertionError):
            r.check_window(start, stop, 28_800)

# ============================================================
# THE FROZEN PILOT
# ============================================================


def test_handoff_tracker_tests_pass_on_the_frozen_pilot():
    """The hand-off's own synthetic tracker tests, run as shipped."""
    src = ROOT / "checks/female_temporal_pilot_v002/source"
    res = subprocess.run([sys.executable, "-B", str(src / "test_tracker.py"), str(src)],
                         capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stderr
    assert "ALL TRACKER TESTS PASSED" in res.stdout


def test_configure_pilot_sets_window_and_refuses_outside_answer_key(tmp_path):
    p = fp.load_pilot()
    video = ROOT / "crab_vids/Crab_Cam_2_3.mp4"
    if not video.is_file():
        pytest.skip("full video not in this checkout")
    fp.configure_pilot(p, tmp_path, video, 0, 600, [300])
    assert (p.START, p.STOP, p.AK_FRAMES, p.VIDEO_KEY) == (0, 600, (300,), "Crab_Cam_2_3")
    with pytest.raises(AssertionError):
        fp.configure_pilot(p, tmp_path, video, 0, 600, [600])
