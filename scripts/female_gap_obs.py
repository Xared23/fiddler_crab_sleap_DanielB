#!/usr/bin/env python3

"""
Write female pilot detections as a gap-bridging observation table.

``scripts/bridge_gaps.py`` (gap bridging, built for the 5-node male skeleton)
reads an observation parquet with the ``prediction_finalize.OBS_SCHEMA``
columns. This script fills that schema from a female pilot output folder and
its raw v008 female detections (threshold 0.05), over a window of frames:

- **tracklets** are the unbroken runs of real detections in each pilot track.
  A run ends wherever the pilot filled a gap (``interp`` rows) or joined at a
  burrow, so gap bridging has to make every link the pilot made itself;
- **rejected rows** (``low_body_score``) are raw detections in no pilot
  track; gap bridging may recover them inside a bridge or at a trajectory end;
- the one female node (FBody) fills ``body_*`` and ``shell_*``; Shoulder,
  Elbow, Claw and Arm are missing (NaN, score 0, not visible), so heading,
  size and claw-side cues are unknown for every tracklet.

A second table, ``tracklets.csv``, maps each tracklet to its pilot track, its
run index and the pilot's flags, so links can be compared with the pilot's.

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import argparse
import json
import sys
from pathlib import Path
from typing import Tuple

# ----- numerics -----
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# ----- local modules -----
sys.path.insert(0, str(Path(__file__).resolve().parent))
from prediction_finalize import NODES, OBS_SCHEMA  # noqa: E402

# ============================================================
# CONSTANTS
# ============================================================

FLAGS = ("flicker", "motionless", "weak", "male_overlap")
CHUNK = 40                     # frames per pilot prediction chunk
MATCH_DECIMALS = 3             # px rounding used to match raw rows to track points

# ============================================================
# TRACKLETS
# ============================================================


def real_run_ids(track: np.ndarray, frame: np.ndarray, kind: np.ndarray) -> np.ndarray:
    """Run index of each real point within its track (``-1`` for interp rows).

    Rows must be sorted by (track, frame). A new run starts at a track's first
    real row and after any interp row or missing frame.
    """
    n = len(track)
    assert len(frame) == n and len(kind) == n, "column lengths differ"
    assert n == 0 or np.all(np.diff(track) >= 0), "rows not sorted by track"
    real = kind == "real"
    run = np.full(n, -1, dtype=np.int64)
    prev_track, prev_frame, prev_real, current = -1, -10, False, -1
    for i in range(n):
        if track[i] != prev_track:
            current, prev_real, prev_frame = -1, False, -10
        if real[i]:
            if not (prev_real and frame[i] == prev_frame + 1):
                current += 1
            run[i] = current
        prev_track, prev_frame, prev_real = track[i], frame[i], real[i]
    return run


def load_window(pilot: Path, f0: int, f1: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Real track points in ``[f0, f1)`` with run ids, and the pilot track table."""
    assert f1 > f0 >= 0, (f0, f1)
    tracks = pd.read_csv(pilot / "tracks.csv")
    pts = pd.read_csv(pilot / "track_points.csv.gz")
    pts = pts.sort_values(["track", "frame"], kind="stable").reset_index(drop=True)
    pts["run"] = real_run_ids(pts["track"].to_numpy(), pts["frame"].to_numpy(),
                              pts["kind"].to_numpy())
    real = pts[(pts["run"] >= 0) & (pts["frame"] >= f0) & (pts["frame"] < f1)].copy()
    assert set(real["track"]) <= set(tracks["track"]), "points for unknown tracks"
    return real.reset_index(drop=True), tracks


def load_raw(pilot: Path, f0: int, f1: int) -> pd.DataFrame:
    """Raw female detections (FBody, else centroid) in ``[f0, f1)``, as the pilot reads them."""
    cdir = pilot / "predict_chunks"
    parts = []
    for s in range(f0 - f0 % CHUNK, f1, CHUNK):
        z = np.load(cdir / f"{s:06d}.npz")
        kp = z["kp"][:, 0].astype(float)
        pos = np.where(np.isfinite(kp).all(1)[:, None], kp, z["cen"].astype(float))
        parts.append(pd.DataFrame({"frame": z["frame"], "x": pos[:, 0], "y": pos[:, 1],
                                   "score": z["cv"].astype(float)}))
    raw = pd.concat(parts, ignore_index=True)
    raw = raw[(raw["frame"] >= f0) & (raw["frame"] < f1)].reset_index(drop=True)
    assert len(raw) > 0, f"no raw detections in {pilot} [{f0}, {f1})"
    assert raw["frame"].nunique() == f1 - f0, "missing frames in raw detections"
    return raw


# ============================================================
# OBSERVATION TABLE
# ============================================================


def mark_tracked(raw: pd.DataFrame, real: pd.DataFrame) -> pd.DataFrame:
    """Raw rows with the matching track point's tracklet key (``-1`` if in no track)."""
    def key(df: pd.DataFrame) -> pd.Series:
        return (df["frame"].astype(str) + ":" + df["x"].round(MATCH_DECIMALS).astype(str)
                + ":" + df["y"].round(MATCH_DECIMALS).astype(str))

    tk = key(real)
    assert tk.is_unique, "two track points share a position"
    lookup = pd.Series(np.arange(len(real)), index=tk.to_numpy())
    idx = lookup.reindex(key(raw).to_numpy()).to_numpy()
    out = raw.copy()
    out["point"] = np.where(np.isnan(idx), -1, np.nan_to_num(idx, nan=-1)).astype(np.int64)
    matched = out.loc[out["point"] >= 0, "point"]
    assert matched.is_unique and len(matched) == len(real), (
        f"{len(matched)} raw rows matched for {len(real)} track points")
    return out


def observation_table(video: str, raw: pd.DataFrame, real: pd.DataFrame) -> pa.Table:
    """Fill ``OBS_SCHEMA`` from raw rows marked by :func:`mark_tracked`."""
    assert {"frame", "x", "y", "score", "point"} <= set(raw.columns), raw.columns
    raw = raw.sort_values(["frame", "point"], kind="stable").reset_index(drop=True)
    n = len(raw)
    acc = raw["point"].to_numpy() >= 0
    p = raw["point"].to_numpy()
    tid = np.full(n, None, dtype=object)
    local = np.full(n, -1, dtype=np.int64)
    tr = real["track"].to_numpy()[np.where(acc, p, 0)]
    rn = real["run"].to_numpy()[np.where(acc, p, 0)]
    tid[acc] = [f"{video}/p{t:06d}r{r:03d}" for t, r in zip(tr[acc], rn[acc])]
    local[acc] = tr[acc] * 1000 + rn[acc]
    inst = raw.groupby("frame").cumcount().to_numpy().astype(np.int32)
    x, y, s = (raw[c].to_numpy(float) for c in ("x", "y", "score"))
    nan = np.full(n, np.nan)
    cols = {
        "video_id": [video] * n, "frame": raw["frame"].to_numpy(np.int64), "instance_index": inst,
        "raw_instance_id": np.arange(n, dtype=np.int64),
        "detection_id": [f"{video}/f{f:06d}/i{i:04d}" for f, i in zip(raw["frame"], inst)],
        "tracklet_id": tid, "tracklet_local_id": np.where(acc, local, None),
        "accepted_for_tracking": acc,
        "rejection_reason": np.where(acc, None, "low_body_score"),
        "incoming_reason": np.where(acc, "linked", None),
        "instance_score": s, "body_x": x, "body_y": y, "body_score": s,
        "centroid_source": ["shell_proxy"] * n, "water": np.zeros(n, bool),
    }
    for node in NODES:
        low = node.lower()
        is_body = node == "Shell"
        cols[f"{low}_x"] = x if is_body else nan
        cols[f"{low}_y"] = y if is_body else nan
        cols[f"{low}_score"] = s if is_body else np.zeros(n)
        cols[f"{low}_visible"] = np.ones(n, bool) if is_body else np.zeros(n, bool)
    table = pa.table({f.name: pa.array(cols[f.name], type=f.type) for f in OBS_SCHEMA},
                     schema=OBS_SCHEMA)
    assert table.num_rows == n, "row count changed"
    return table


def tracklet_table(video: str, real: pd.DataFrame, tracks: pd.DataFrame) -> pd.DataFrame:
    """One row per tracklet: pilot track, run index, frames and the pilot's flags."""
    g = real.groupby(["track", "run"])["frame"].agg(["min", "max", "size"]).reset_index()
    g.columns = ["track", "run", "start", "end", "n_frames"]
    g.insert(0, "tracklet_id", [f"{video}/p{t:06d}r{r:03d}" for t, r in zip(g["track"], g["run"])])
    g = g.merge(tracks[["track"] + list(FLAGS)], on="track", how="left", validate="many_to_one")
    assert g["tracklet_id"].is_unique, "duplicate tracklet ids"
    assert np.all(g["n_frames"] == g["end"] - g["start"] + 1), "a run has a hole"
    return g


# ============================================================
# __main__
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])

    # ----- required -----
    parser.add_argument("--pilot", type=Path, required=True, help="pilot output folder")
    parser.add_argument("--video", required=True, help="video id, e.g. Crab_Cam_2_3")
    parser.add_argument("--frames", type=int, nargs=2, required=True, metavar=("F0", "F1"),
                        help="half-open frame window")
    parser.add_argument("--out", type=Path, required=True, help="output folder")

    args = parser.parse_args()

    # =========================================================
    # BUILD
    # =========================================================
    f0, f1 = args.frames
    real, tracks = load_window(args.pilot, f0, f1)
    raw = mark_tracked(load_raw(args.pilot, f0, f1), real)
    obs = observation_table(args.video, raw, real)
    tl = tracklet_table(args.video, real, tracks)

    # =========================================================
    # WRITE
    # =========================================================
    args.out.mkdir(parents=True, exist_ok=True)
    pq.write_table(obs, args.out / "observations.parquet", compression="zstd")
    tl.to_csv(args.out / "tracklets.csv", index=False)
    info = {"video": args.video, "frames": [f0, f1], "pilot": str(args.pilot),
            "rows": obs.num_rows, "accepted": int((raw["point"] >= 0).sum()),
            "rejected": int((raw["point"] < 0).sum()), "tracklets": len(tl),
            "pilot_tracks": int(tl["track"].nunique())}
    (args.out / "INPUT.json").write_text(json.dumps(info, indent=1) + "\n")
    print(json.dumps(info), flush=True)
