#!/usr/bin/env python3

"""
Run the collaborator's frozen female temporal pilot (v002) on this repository's data.

The hand-off's ``pilot.py`` (checks/female_temporal_pilot_v002/source/pilot.py)
is a reference implementation tied to its original cluster; it is loaded by
path, never edited, and refused unless its sha256 is the one recorded in
docs/handoff_v008/SHA256SUMS.repo. Copy of the track half of the pinned
``v008_pilot_runner.py`` (frozen in ``legacy/scripts/``), which supplies the
pieces the pilot expects from its cluster:

- the male table and the 0.2-threshold female baseline that ``pilot.py``
  reads from full-video parquet files, built from ``crab predict v008``
  chunks (``fiddler_crab.predict.v008``);
- the pilot's paths and window, then its own ``stage_track``, unchanged. The
  pilot's ``load_low`` reads ``OUT/predict_chunks``; that path is linked to
  ``--female-chunks``, so one full-video prediction serves every window on its
  40-frame grid.

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import argparse
import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, Sequence

# ----- local modules -----
from fiddler_crab.io.receipts import sha256
from fiddler_crab.paths import PROJECT_ROOT
from fiddler_crab.predict.v008 import (check_window, female_baseline_table, load_chunks, male_table,
                                       video_frames, write_json)

# ============================================================
# CONSTANTS
# ============================================================

PILOT_SOURCE: Path = PROJECT_ROOT / "checks/female_temporal_pilot_v002/source/pilot.py"
PILOT_SHA256 = "7f45ce1de9b64cece0c10928d4a747eda8469d6b4ff82d40a19771dc7ab3a946"
DEFAULT_AK_FRAMES = (20928, 21600)          # the hand-off's answer-key frames (Crab_Cam_2_3)

# ============================================================
# THE FROZEN PILOT
# ============================================================


def load_pilot(source: Path = PILOT_SOURCE, expected_sha256: str = PILOT_SHA256) -> ModuleType:
    """Import the frozen hand-off ``pilot.py`` under the name ``pilot``, after checking its hash."""
    assert source.is_file(), f"missing {source}"
    digest = sha256(source)
    if digest != expected_sha256:
        raise RuntimeError(f"{source} has sha256 {digest}, not the frozen {expected_sha256}; refusing to run it")
    spec = importlib.util.spec_from_file_location("pilot", source)
    assert spec is not None and spec.loader is not None, "cannot load pilot.py"
    mod = importlib.util.module_from_spec(spec)
    sys.modules["pilot"] = mod
    spec.loader.exec_module(mod)
    return mod


def configure_pilot(p: Any, out: Path, video: Path, start: int, stop: int,
                    ak_frames: Sequence[int]) -> None:
    """Point the pilot's module-level paths and window at this repository.

    ``p`` is the loaded ``pilot`` module (typed ``Any``: its names exist only
    at run time).
    """
    assert all(start <= f < stop for f in ak_frames), f"answer-key frames {ak_frames} outside the window"
    assert video.is_file(), f"missing video {video}"
    p.ROOT, p.OUT, p.VIDEO, p.VIDEO_KEY = PROJECT_ROOT, out, video, video.stem
    p.START, p.STOP, p.AK_FRAMES = start, stop, tuple(int(f) for f in ak_frames)


def track(args: argparse.Namespace) -> int:
    """Build the pilot's inputs from the chunk folders and run its ``stage_track``."""
    out, video = Path(args.out), Path(args.video)
    fdir, mdir = Path(args.female_chunks), Path(args.male_chunks)
    out.mkdir(parents=True, exist_ok=True)
    female = load_chunks(fdir, args.start, args.stop)
    tables = {"female": female_baseline_table(female),
              "male": male_table(load_chunks(mdir, args.start, args.stop))}
    link = out / "predict_chunks"
    if not link.exists():
        link.symlink_to(fdir.resolve(), target_is_directory=True)
    assert link.resolve() == fdir.resolve(), f"{link} points elsewhere than {fdir}"
    p: Any = load_pilot()
    configure_pilot(p, out, video, args.start, args.stop, args.ak_frames)
    p.load_parquet = lambda sex: tables[sex]
    marker = out / "PREDICT_COMPLETE.json"
    if not marker.exists():
        write_json(marker, {"video": video.stem, "start": args.start, "stop": args.stop,
                            "female_chunks": str(fdir), "male_chunks": str(mdir),
                            "detections": int(len(female["frame"]))})
    return int(p.stage_track())

# ============================================================
# __main__
# ============================================================


if __name__ == "__main__":

    parser = argparse.ArgumentParser(prog="crab tracklets female-pilot", description=__doc__.split("\n\n")[0])

    # ----- required -----
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--stop", type=int, required=True, help="exclusive")
    parser.add_argument("--out", type=Path, required=True, help="pilot output folder")
    parser.add_argument("--female-chunks", type=Path, required=True, help="female predict folder (threshold 0.05)")
    parser.add_argument("--male-chunks", type=Path, required=True, help="male predict folder (threshold 0.2)")

    # ----- optional -----
    parser.add_argument("--ak-frames", type=int, nargs="+", default=list(DEFAULT_AK_FRAMES),
                        help="answer-key frames inside the window")

    args = parser.parse_args()

    # =========================================================
    # RUN
    # =========================================================
    check_window(args.start, args.stop, video_frames(args.video))
    code = track(args)
    print("Done." if code == 0 else f"exit {code}", flush=True)
    sys.exit(code)
