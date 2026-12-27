#!/usr/bin/env python3

"""
Tests for fiddler_crab.review.burrow_alignment (`crab review burrows`).

The pilot's own ``burrow_alignment`` needs the full video and the burrow
labels, so it is faked; the window checks and the records are real, on the
synthetic ``grey_video``.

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
from types import ModuleType
from typing import Dict, List, Tuple

# ----- testing -----
import pytest

# ----- local modules -----
from fiddler_crab import cli
from fiddler_crab.review import burrow_alignment as ba
from fiddler_crab.tracklets import female_pilot

# ============================================================
# HELPERS
# ============================================================


def fake_pilot(seen: List[Tuple]) -> ModuleType:
    """A pilot whose ``burrow_alignment`` records its window and returns fixed statistics."""
    p = ModuleType("pilot")

    class Frames:
        def __init__(self, video: Path) -> None:
            self.video = video

    def burrow_alignment(reader: Frames) -> Tuple[List, Dict]:
        seen.append((p.START, p.STOP, p.OUT.name, reader.video.name))
        (p.OUT / "burrows_overlay_zoom.jpg").write_bytes(b"jpg")
        return [], {"v001_rejected_shift_px": [-7, -9], "z_score_vs_all_shifts": 3.14159,
                    "z_score_zero_shift": 2.71828}

    p.Frames, p.burrow_alignment = Frames, burrow_alignment
    return p

# ============================================================
# TESTS
# ============================================================


def test_check_times_runs_one_window_per_frame(grey_video: Path, tmp_path: Path,
                                               monkeypatch: pytest.MonkeyPatch) -> None:
    seen: List[Tuple] = []
    monkeypatch.setattr(ba, "load_pilot", lambda: fake_pilot(seen))
    rows = ba.check_times(grey_video, [0, 120], tmp_path)
    assert seen == [(0, 60, "f000000", "grey.mp4"), (120, 180, "f000120", "grey.mp4")]
    assert [r["frame"] for r in rows] == [0, 120] and rows[0]["z_score_zero_shift"] == 2.71828
    assert (tmp_path / "f000120/burrows_overlay_zoom.jpg").is_file()


@pytest.mark.parametrize("frames", [[], [15], [150], [-30]])
def test_check_times_refuses_windows_the_reader_cannot_serve(grey_video: Path, tmp_path: Path,
                                                             monkeypatch: pytest.MonkeyPatch,
                                                             frames: List[int]) -> None:
    monkeypatch.setattr(ba, "load_pilot", lambda: fake_pilot([]))
    with pytest.raises(AssertionError):
        ba.check_times(grey_video, frames, tmp_path)


def test_cli_writes_the_alignment_records(grey_video: Path, tmp_path: Path,
                                          monkeypatch: pytest.MonkeyPatch) -> None:
    seen: List[Tuple] = []
    # the command imports load_pilot from female_pilot when it runs
    monkeypatch.setattr(female_pilot, "load_pilot", lambda: fake_pilot(seen))
    monkeypatch.delitem(sys.modules, "fiddler_crab.review.burrow_alignment", raising=False)
    monkeypatch.setattr(sys, "argv", ["crab"])
    cli.main(["review", "burrows", "--video", str(grey_video), "--out", str(tmp_path), "--frames", "0", "90"])
    records = json.loads((tmp_path / "ALIGNMENT.json").read_text())
    assert [r["frame"] for r in records] == [0, 90] and len(seen) == 2
