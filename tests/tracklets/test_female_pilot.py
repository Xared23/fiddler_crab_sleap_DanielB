#!/usr/bin/env python3

"""
Tests for fiddler_crab.tracklets.female_pilot (no video decoding: the pilot is faked).

The real pilot's track stage needs the full video; it was checked against the
frozen v008 runner on Crab_Cam_2_3 frames 20880-21119 (all 14 outputs equal).

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import argparse
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Dict, List

# ----- numerics -----
import numpy as np
import pytest

# ----- local modules -----
from fiddler_crab.io.receipts import sha256
from fiddler_crab.paths import PROJECT_ROOT
from fiddler_crab.predict import v008
from fiddler_crab.tracklets import female_pilot as fp

# ============================================================
# HELPERS
# ============================================================


def write_chunks(folder: Path, start: int, stop: int, n_nodes: int, seed: int) -> None:
    """Chunk files for [start, stop) as ``crab predict v008`` names them, three detections a frame."""
    folder.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    for s in v008.chunk_starts(start, stop):
        frames = np.arange(s, min(s + v008.CHUNK, stop))
        n = 3 * len(frames)
        np.savez(folder / f"{s:06d}.npz", frame=np.repeat(frames, 3), slot=np.tile(np.arange(3), len(frames)),
                 kp=rng.uniform(0, 100, (n, n_nodes, 2)).astype(np.float32),
                 kp_scores=rng.uniform(0, 1, (n, n_nodes)).astype(np.float32),
                 cen=rng.uniform(0, 100, (n, 2)).astype(np.float32),
                 cv=rng.uniform(0.05, 1, n).astype(np.float32),
                 instance_score=rng.uniform(0.05, 1, n).astype(np.float32), frames_done=frames)


def fake_pilot(calls: List[Dict]) -> ModuleType:
    """A module with the pilot's settable names and a ``stage_track`` that records its inputs."""
    p = ModuleType("pilot")

    def stage_track() -> int:
        calls.append({"female": p.load_parquet("female"), "male": p.load_parquet("male"),
                      "window": (p.START, p.STOP, p.AK_FRAMES, p.VIDEO_KEY, p.OUT)})
        return 0

    p.stage_track = stage_track
    return p

# ============================================================
# LOADER
# ============================================================


def test_load_pilot_checks_the_hash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "pilot.py"
    source.write_text("ANSWER = 42\n")
    with pytest.raises(RuntimeError, match="refusing"):
        fp.load_pilot(source)
    monkeypatch.delitem(sys.modules, "pilot", raising=False)
    assert fp.load_pilot(source, sha256(source)).ANSWER == 42
    assert sys.modules["pilot"].ANSWER == 42


def test_frozen_pilot_has_the_recorded_hash() -> None:
    sums = (PROJECT_ROOT / "docs/handoff_v008/SHA256SUMS.repo").read_text().split("\n")
    recorded = [line.split()[0] for line in sums if line.endswith("female_temporal_pilot_v002/source/pilot.py")]
    assert recorded == [fp.PILOT_SHA256] == [sha256(fp.PILOT_SOURCE)]

# ============================================================
# TRACK
# ============================================================


def test_track_feeds_the_pilot_its_tables(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    video = tmp_path / "Crab_Cam_9_9.mp4"
    video.write_bytes(b"not decoded here")
    write_chunks(tmp_path / "female", 1200, 1290, 1, 0)
    write_chunks(tmp_path / "male", 1200, 1290, 5, 1)
    calls: List[Dict] = []
    monkeypatch.setattr(fp, "load_pilot", lambda: fake_pilot(calls))
    args = argparse.Namespace(video=video, start=1200, stop=1290, out=tmp_path / "out",
                              female_chunks=tmp_path / "female", male_chunks=tmp_path / "male", ak_frames=[1230])
    assert fp.track(args) == 0
    (call,) = calls
    assert call["window"] == (1200, 1290, (1230,), "Crab_Cam_9_9", tmp_path / "out")
    assert len(call["male"]) == 3 * 90 and list(call["male"].columns)[:3] == ["frame", "Shell_x", "Shell_y"]
    assert len(call["female"]) <= 3 * 90 and call["female"]["frame"].between(1200, 1289).all()
    assert (tmp_path / "out/predict_chunks").resolve() == (tmp_path / "female").resolve()
    marker = (tmp_path / "out/PREDICT_COMPLETE.json").read_bytes()
    # a second run reuses the link and the marker
    assert fp.track(args) == 0 and (tmp_path / "out/PREDICT_COMPLETE.json").read_bytes() == marker


def test_track_refuses_a_link_to_other_chunks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    video = tmp_path / "v.mp4"
    video.write_bytes(b"")
    for name in ("female", "male", "other"):
        write_chunks(tmp_path / name, 0, 40, 5 if name == "male" else 1, 0)
    (tmp_path / "out").mkdir()
    (tmp_path / "out/predict_chunks").symlink_to(tmp_path / "other")
    monkeypatch.setattr(fp, "load_pilot", lambda: fake_pilot([]))
    args = argparse.Namespace(video=video, start=0, stop=40, out=tmp_path / "out", female_chunks=tmp_path / "female",
                              male_chunks=tmp_path / "male", ak_frames=[])
    with pytest.raises(AssertionError, match="points elsewhere"):
        fp.track(args)


def test_configure_pilot_refuses_answer_frames_outside_the_window(tmp_path: Path) -> None:
    video = tmp_path / "Crab_Cam_2_3.mp4"
    video.write_bytes(b"")
    p = SimpleNamespace()
    fp.configure_pilot(p, tmp_path, video, 0, 600, [300])
    assert (p.ROOT, p.START, p.STOP, p.AK_FRAMES, p.VIDEO_KEY) == (PROJECT_ROOT, 0, 600, (300,), "Crab_Cam_2_3")
    with pytest.raises(AssertionError, match="outside the window"):
        fp.configure_pilot(p, tmp_path, video, 0, 600, [600])
    with pytest.raises(AssertionError, match="missing video"):
        fp.configure_pilot(p, tmp_path, tmp_path / "none.mp4", 0, 600, [])
