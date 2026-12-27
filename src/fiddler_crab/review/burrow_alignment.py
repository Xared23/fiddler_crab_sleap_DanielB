#!/usr/bin/env python3

"""
Check that the hand-labelled burrows line up with a video at several times.

Runs the frozen pilot's own ``burrow_alignment`` (checks/female_temporal_pilot_v002/
source/pilot.py) on short windows spread over a video. For each window it records
the shift that makes the burrow points darkest, its z-score against all shifts in
+-120 px, the z-score of zero shift, and writes the pilot's overlay images. The
pilot found an automatic shift of (-7, -9) px "clearly wrong" by eye on Cam 2_3, so
the overlays, not the fitted shift, decide (docs/handoff_v008/README.md, "Burrows").

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import argparse
import json
from pathlib import Path
from typing import Dict, List

# ----- local modules -----
from fiddler_crab.predict.v008 import KEYFRAME, video_frames
from fiddler_crab.tracklets.female_pilot import configure_pilot, load_pilot

# ============================================================
# CORE
# ============================================================


def check_times(video: Path, frames: List[int], out: Path) -> List[Dict]:
    """Run the pilot's burrow alignment on a 60-frame window at each keyframe in ``frames``.

    Parameters
    ----------
    video : Path
        Full video.
    frames : List[int]
        Keyframe-aligned window starts.
    out : Path
        Folder; one subfolder ``f<frame>`` per window with the overlays.

    Returns
    -------
    List[Dict]
        One record per window: the pilot's alignment info plus ``frame``.
    """
    n = video_frames(video)
    assert frames and all(f % KEYFRAME == 0 and 0 <= f <= n - 60 for f in frames), frames
    p = load_pilot()
    reader = p.Frames(video)
    rows = []
    for f in frames:
        d = out / f"f{f:06d}"
        d.mkdir(parents=True, exist_ok=True)
        configure_pilot(p, d, video, f, f + 60, [])
        _, info = p.burrow_alignment(reader)
        rows.append({"frame": f, **info})
        print(f, info["v001_rejected_shift_px"], round(info["z_score_vs_all_shifts"], 1),
              round(info["z_score_zero_shift"], 1), flush=True)
    assert len(rows) == len(frames), "one record per window"
    return rows

# ============================================================
# __main__
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(prog="crab review burrows", description=__doc__.split("\n\n")[0])

    # ----- required -----
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)

    # ----- optional -----
    parser.add_argument("--frames", type=int, nargs="+", default=[0, 7200, 14400, 21600, 28710])

    args = parser.parse_args()

    # =========================================================
    # RUN
    # =========================================================
    records = check_times(args.video, args.frames, args.out)
    (args.out / "ALIGNMENT.json").write_text(json.dumps(records, indent=1, default=float))
    print("Done.", flush=True)
