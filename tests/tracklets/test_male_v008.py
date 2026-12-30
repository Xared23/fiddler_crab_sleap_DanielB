#!/usr/bin/env python3

"""
Tests for fiddler_crab.tracklets.male_v008 (body-first tracklets from v008 male chunks).

Synthetic chunks: crabs walking 1 px per frame, Shoulder 30 px from Shell, so
the tracker's own tests say what the identities must be.

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import json
import sys
from pathlib import Path
from typing import Dict, List, Sequence

# ----- numerics -----
import numpy as np
import pandas as pd
import pytest
import yaml

# ----- testing -----
from hypothesis import given, settings
from hypothesis import strategies as st

# ----- local modules -----
from fiddler_crab import cli
from fiddler_crab.paths import PROJECT_ROOT
from fiddler_crab.tracklets import male_v008 as mv
from fiddler_crab.tracklets.body_first import Tracker

# ============================================================
# CONSTANTS
# ============================================================

CONFIG: Dict = yaml.safe_load((PROJECT_ROOT / "configs/tracking/body_first_v001.yaml").read_text())
SIZE = 1000

# ============================================================
# HELPERS
# ============================================================


def write_chunks(folder: Path, start: int, stop: int, crabs: Sequence[float], empty: Sequence[int] = ()) -> int:
    """40-frame chunks of ``len(crabs)`` crabs walking right from x = 100 at heights ``crabs``.

    Frames in ``empty`` have no detections. Returns the number of detections.
    """
    folder.mkdir(parents=True, exist_ok=True)
    total = 0
    for s in range(start, stop, 40):
        frames = [f for f in range(s, min(s + 40, stop)) if f not in empty]
        n = len(frames) * len(crabs)
        kp = np.zeros((n, 5, 2), np.float32)
        frame = np.repeat(frames, len(crabs)).astype(np.int64)
        kp[:, 0, 0] = 100 + (frame - start)                       # Shell x: 1 px per frame
        kp[:, 0, 1] = np.tile(crabs, len(frames))                 # Shell y
        kp[:, 1] = kp[:, 0] + [0.0, 30.0]                         # Shoulder 30 px below
        kp[:, 2:] = kp[:, :1] + [[15.0, 15.0]]                    # limbs somewhere near
        kp[::7, 4] = np.nan                                       # some Arm nodes missing
        scores = np.full((n, 5), 0.9, np.float32)
        np.savez(folder / f"{s:06d}.npz", frame=frame, slot=np.zeros(n, np.int64), kp=kp, kp_scores=scores,
                 cen=kp[:, 0], cv=np.full(n, 0.8, np.float32), instance_score=np.full(n, 0.8, np.float32),
                 frames_done=np.arange(s, min(s + 40, stop)))
        total += n
    return total

# ============================================================
# CHUNKS -> FRAMES
# ============================================================


@settings(max_examples=60, deadline=None)
@given(frames=st.lists(st.integers(0, 49), max_size=200).map(sorted))
def test_window_frames_cover_every_row_once(frames: List[int]) -> None:
    arr = np.asarray(frames, dtype=np.int64)
    seen: List[int] = []
    for index, lo, hi in mv.window_frames(arr, 0, 50):
        assert (arr[lo:hi] == index).all()
        seen.extend(range(lo, hi))
    assert seen == list(range(len(arr)))


def test_window_frames_refuse_unsorted_rows() -> None:
    with pytest.raises(AssertionError, match="frame order"):
        list(mv.window_frames(np.array([3, 1]), 0, 5))


def test_structured_marks_missing_nodes_invisible() -> None:
    kp = np.zeros((2, 5, 2), np.float32)
    kp[1, 3] = np.nan
    instances, points = mv.structured({"kp": kp, "kp_scores": np.ones((2, 5)), "frame": np.array([0, 0]),
                                       "instance_score": np.array([0.5, 0.6])})
    assert points["visible"].tolist() == [[True] * 5, [True, True, True, False, True]]
    assert instances["score"].tolist() == [0.5, 0.6]
    with pytest.raises(AssertionError):
        mv.structured({"kp": np.zeros((1, 1, 2)), "kp_scores": np.ones((1, 1)), "frame": np.zeros(1),
                       "instance_score": np.ones(1)})

# ============================================================
# TRACKING
# ============================================================


def test_walking_crabs_keep_identity_across_chunks(tmp_path: Path) -> None:
    n = write_chunks(tmp_path / "chunks", 400, 480, [200.0, 500.0, 800.0])
    summary = mv.derive_tracks_v008(tmp_path / "chunks", 400, 480, tmp_path / "out", "Cam", CONFIG, SIZE, SIZE)
    assert summary["observations"] == n == 240 and summary["tracklets"] == 3
    tracks = pd.read_parquet(tmp_path / "out/tracklets.parquet")
    assert tracks["length"].tolist() == [80, 80, 80] and set(tracks["start_frame"]) == {400}
    obs = pd.read_parquet(tmp_path / "out/observations.parquet")
    assert obs["accepted_for_tracking"].all() and obs["frame"].between(400, 479).all()
    assert obs["arm_visible"].eq(obs["arm_x"].notna()).all() and (~obs["arm_visible"]).sum() == 2 * 18
    assert obs["detection_id"].is_unique
    assert json.loads((tmp_path / "out/TRACKLETS_COMPLETE.json").read_text())["chunks"].keys() == {"000400.npz",
                                                                                                  "000440.npz"}


def test_an_empty_frame_ends_every_tracklet(tmp_path: Path) -> None:
    write_chunks(tmp_path / "chunks", 0, 80, [300.0, 600.0], empty=[50])
    summary = mv.derive_tracks_v008(tmp_path / "chunks", 0, 80, tmp_path / "out", "Cam", CONFIG, SIZE, SIZE)
    tracks = pd.read_parquet(tmp_path / "out/tracklets.parquet")
    assert summary["tracklets"] == 4 and sorted(tracks["length"]) == [29, 29, 50, 50]
    assert (tracks.loc[tracks["end_frame"] == 49, "termination_reason"] == "empty_frame").all()


@settings(max_examples=15, deadline=None)
@given(ys=st.lists(st.floats(50, 900), min_size=1, max_size=4, unique=True))
def test_same_ids_as_the_tracker_fed_directly(tmp_path_factory: pytest.TempPathFactory, ys: List[float]) -> None:
    folder = tmp_path_factory.mktemp("v008")
    write_chunks(folder / "chunks", 0, 40, ys)
    mv.derive_tracks_v008(folder / "chunks", 0, 40, folder / "out", "Cam", CONFIG, SIZE, SIZE)
    obs = pd.read_parquet(folder / "out/observations.parquet")
    arr = dict(np.load(folder / "chunks/000000.npz"))
    _, points = mv.structured(arr)
    tracker = Tracker("Cam", SIZE, SIZE, CONFIG)
    direct = np.concatenate([tracker.process(mv.frame_of(i, points[lo:hi]))["ids"]
                             for i, lo, hi in mv.window_frames(arr["frame"], 0, 40)])
    got = obs["tracklet_local_id"].fillna(-1).astype(int).to_numpy()
    assert np.array_equal(got, direct)


def test_refuses_an_existing_folder_and_missing_chunks(tmp_path: Path) -> None:
    write_chunks(tmp_path / "chunks", 0, 40, [300.0])
    (tmp_path / "out").mkdir()
    with pytest.raises(FileExistsError):
        mv.derive_tracks_v008(tmp_path / "chunks", 0, 40, tmp_path / "out", "Cam", CONFIG, SIZE, SIZE)
    with pytest.raises(AssertionError, match="missing"):
        mv.derive_tracks_v008(tmp_path / "chunks", 0, 80, tmp_path / "new", "Cam", CONFIG, SIZE, SIZE)

# ============================================================
# THE COMMAND
# ============================================================


def test_cli_writes_tables_with_the_run_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                             capsys: pytest.CaptureFixture) -> None:
    write_chunks(tmp_path / "chunks", 0, 40, [300.0, 700.0])
    monkeypatch.delitem(sys.modules, "fiddler_crab.tracklets.male_v008", raising=False)
    monkeypatch.setattr(sys, "argv", ["crab"])
    cli.main(["tracklets", "male-v008", "--chunks", str(tmp_path / "chunks"), "--start", "0", "--stop", "40",
              "--out", str(tmp_path / "out"), "--width", "1000", "--height", "1000", "--video-id", "Cam",
              "--dataset-id", "myrun"])
    assert json.loads(capsys.readouterr().out)["tracklets"] == 2
    ids = pd.read_parquet(tmp_path / "out/tracklets.parquet")["tracklet_id"]
    assert ids.str.startswith("myrun/Cam/t").all()
