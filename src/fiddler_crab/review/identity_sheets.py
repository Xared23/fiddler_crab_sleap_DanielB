#!/usr/bin/env python3

"""
Picture sheets for checking whether pilot female tracks keep one crab across gaps.

Hand-off direction 3 (docs/handoff_v008/PLAN.md, "Next steps"): "on a few long
tracks, look at the video and confirm the track stays on one crab, especially
across gaps that were filled in or joined at a burrow". This script picks those
gaps from a pilot folder's ``track_points.csv.gz`` and ``tracks.csv``, decodes
the exact frames around each one, and writes one sheet row per gap:

- ``fill`` gaps: 5-10 missing frames bridged by straight-line interpolation;
- ``burrow`` joins: 11-60 missing frames, re-linked at a burrow (never filled);
- ``burrow_long`` joins: more than 60 missing frames (> 2 s), sampled separately
  because most joins are short and long ones carry the identity risk.

Each tile is a 128 px crop around the track's position (the last real position
during a burrow gap), shown at 2x. Marks: red = this track, real detection;
yellow = this track, interpolated; cyan = any other pilot track at that frame.
Sampling is seeded and recorded in ``events.csv``; the verdict columns are
for the reviewer.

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
from typing import Dict, List, Tuple

# ----- numerics -----
import numpy as np
import pandas as pd

# ============================================================
# CONSTANTS
# ============================================================

FILL_MIN, FILL_MAX = 5, 10          # missing frames of a straight-line fill
BURROW_MIN = 11                     # more missing frames than this can only be a burrow join
BURROW_LONG = 61                    # burrow joins of > 2 s are sampled as their own stratum
KINDS = ("fill", "burrow", "burrow_long")
CONTEXT = 15                        # frames shown before and after each gap
CROP, SCALE = 128, 2
TIME_BASE = 1001                    # pts per frame at 1/30000 s

# ============================================================
# EVENT SELECTION
# ============================================================


def track_gaps(points: pd.DataFrame) -> pd.DataFrame:
    """Every gap between consecutive real detections of every track.

    Parameters
    ----------
    points : pd.DataFrame
        ``track_points.csv.gz`` rows: ``track, frame, x, y, score, kind``.

    Returns
    -------
    pd.DataFrame
        One row per gap: ``track, f0, f1, missing, x0, y0, x1, y1``, where
        ``f0``/``f1`` are the real frames on either side.
    """
    assert {"track", "frame", "x", "y", "kind"} <= set(points.columns), points.columns
    real = points[points["kind"] == "real"].sort_values(["track", "frame"])
    nxt = real.groupby("track").shift(-1)
    g = pd.DataFrame({"track": real["track"], "f0": real["frame"], "f1": nxt["frame"],
                      "x0": real["x"], "y0": real["y"], "x1": nxt["x"], "y1": nxt["y"]}).dropna()
    g["f1"] = g["f1"].astype(np.int64)
    g["missing"] = g["f1"] - g["f0"] - 1
    g = g[g["missing"] >= 1].reset_index(drop=True)
    assert (g["f1"] > g["f0"]).all(), "gaps must run forward in time"
    return g


def pick_events(gaps: pd.DataFrame, tracks: pd.DataFrame, n_each: int, min_s: float,
                seed: int) -> pd.DataFrame:
    """Seeded sample of fill gaps and burrow joins on long, unflagged tracks.

    Parameters
    ----------
    gaps : pd.DataFrame
        Output of :func:`track_gaps`.
    tracks : pd.DataFrame
        ``tracks.csv`` (duration and flag columns).
    n_each : int
        Events per kind (fewer if fewer exist).
    min_s : float
        Minimum track duration in seconds.
    seed : int
        Sampling seed.

    Returns
    -------
    pd.DataFrame
        The chosen gaps with a ``kind`` column, ordered by kind and frame.
    """
    assert n_each >= 1 and min_s >= 0, (n_each, min_s)
    flags = tracks[["motionless", "weak", "male_overlap", "flicker"]].astype(bool).any(axis=1)
    ok = set(tracks.loc[(tracks["duration_s"] >= min_s) & ~flags, "track"])
    g = gaps[gaps["track"].isin(ok)].copy()
    g["kind"] = np.select([g["missing"] >= BURROW_LONG, g["missing"] >= BURROW_MIN, g["missing"] >= FILL_MIN],
                          ["burrow_long", "burrow", "fill"], "short")
    rng = np.random.default_rng(seed)
    out = []
    for kind in KINDS:
        pool = g[g["kind"] == kind]
        take = rng.choice(len(pool), size=min(n_each, len(pool)), replace=False) if len(pool) else []
        out.append(pool.iloc[np.sort(np.asarray(take, int))])
    ev = pd.concat(out).sort_values(["kind", "f0"]).reset_index(drop=True)
    assert set(ev["kind"]) <= set(KINDS), set(ev["kind"])
    return ev


def tile_frames(f0: int, f1: int) -> List[int]:
    """Frames shown for one gap: context before, the gap ends and middle, context after."""
    assert f1 > f0 + 1, (f0, f1)
    mid = [f0 + (f1 - f0) // 3, f0 + 2 * (f1 - f0) // 3] if f1 - f0 > 3 else [(f0 + f1) // 2]
    return sorted(set([f0 - CONTEXT, f0 - 1, f0] + mid + [f1, f1 + 1, f1 + CONTEXT]))

# ============================================================
# VIDEO
# ============================================================


def decode_frames(video: Path, frames: List[int]) -> Dict[int, np.ndarray]:
    """Exact RGB frames by index, decoding forward from the preceding keyframe."""
    import av
    assert video.is_file(), f"missing video {video}"
    want = sorted(set(int(f) for f in frames))
    assert want and want[0] >= 0, want[:3]
    got: Dict[int, np.ndarray] = {}
    with av.open(str(video)) as c:
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        assert s.time_base.denominator == 30000, s.time_base
        for f in want:
            if f in got:
                continue
            c.seek(f * TIME_BASE, stream=s, backward=True, any_frame=False)
            for fr in c.decode(s):
                k = fr.pts // TIME_BASE
                if k in want and k not in got:
                    got[k] = fr.to_ndarray(format="rgb24")
                if k >= f:
                    break
    missing = [f for f in want if f not in got]
    assert not missing, f"frames not decoded: {missing[:5]}"
    return got


def draw_tile(rgb: np.ndarray, centre: Tuple[float, float], marks: List[Tuple[float, float, str]],
              label: str) -> np.ndarray:
    """A ``CROP`` px crop at ``centre`` (scaled by ``SCALE``) with coloured marks."""
    import cv2
    assert rgb.ndim == 3 and rgb.shape[2] == 3, rgb.shape
    assert np.isfinite(centre).all(), centre
    colours = {"real": (0, 0, 255), "interp": (0, 210, 255), "other": (255, 220, 0)}
    h, w = rgb.shape[:2]
    x0, y0 = int(round(centre[0])) - CROP // 2, int(round(centre[1])) - CROP // 2
    c = np.full((CROP, CROP, 3), 40, np.uint8)
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x0 + CROP, w), min(y0 + CROP, h)
    if sx1 > sx0 and sy1 > sy0:         # no overlap: keep the padding (D-026)
        c[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = rgb[sy0:sy1, sx0:sx1]
    t = cv2.cvtColor(cv2.resize(c, (CROP * SCALE, CROP * SCALE), interpolation=cv2.INTER_CUBIC),
                     cv2.COLOR_RGB2BGR)
    for x, y, kind in marks:
        px, py = int((x - x0) * SCALE), int((y - y0) * SCALE)
        if 0 <= px < CROP * SCALE and 0 <= py < CROP * SCALE:
            cv2.circle(t, (px, py), 12 if kind == "other" else 18, colours[kind], 2)
    cv2.putText(t, label, (4, CROP * SCALE - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return t

# ============================================================
# SHEETS
# ============================================================


def event_row(ev: pd.Series, points: pd.DataFrame, imgs: Dict[int, np.ndarray]) -> List[np.ndarray]:
    """Tiles for one gap, each centred on the track (last real position when absent)."""
    tid = int(ev["track"])
    assert int(ev["f1"]) > int(ev["f0"]), ev
    tiles = []
    for f in tile_frames(int(ev["f0"]), int(ev["f1"])):
        at = points[points["frame"] == f]
        own = at[at["track"] == tid]
        centre = (own["x"].iloc[0], own["y"].iloc[0]) if len(own) else (ev["x0"], ev["y0"])
        marks = [(x, y, "other") for x, y in at.loc[at["track"] != tid, ["x", "y"]].values]
        marks += [(x, y, k) for x, y, k in own[["x", "y", "kind"]].values]
        tiles.append(draw_tile(imgs[f], centre, marks, f"f{f} {'' if len(own) else 'absent'}"))
    assert tiles, "no tiles"
    return tiles


def write_sheet(path: Path, rows: List[List[np.ndarray]], labels: List[str]) -> None:
    """Stack event rows (padded to the widest) under a text label column."""
    import cv2
    assert len(rows) == len(labels) and rows, (len(rows), len(labels))
    side, lab_w = CROP * SCALE, 300
    cols = max(len(r) for r in rows)
    sheet = np.full((len(rows) * (side + 4), lab_w + cols * (side + 4), 3), 25, np.uint8)
    for i, (tiles, text) in enumerate(zip(rows, labels)):
        y = i * (side + 4)
        for k, line in enumerate(text.split("\n")):
            cv2.putText(sheet, line, (6, y + 24 + 24 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 1,
                        cv2.LINE_AA)
        for j, t in enumerate(tiles):
            x = lab_w + j * (side + 4)
            sheet[y:y + side, x:x + side] = t
    cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    assert path.is_file(), f"not written: {path}"

# ============================================================
# __main__
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(prog="crab review identity-sheets", description=__doc__.split("\n\n")[0])

    # ----- required -----
    parser.add_argument("--pilot", type=Path, required=True, help="folder with tracks.csv, track_points.csv.gz")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)

    # ----- optional -----
    parser.add_argument("--n-each", type=int, default=8)
    parser.add_argument("--min-duration-s", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--per-sheet", type=int, default=6)

    args = parser.parse_args()
    assert not (args.out / "events.csv").exists(), f"{args.out} already has events.csv; refusing to overwrite"
    args.out.mkdir(parents=True, exist_ok=True)

    # =========================================================
    # PICK GAPS
    # =========================================================
    points = pd.read_csv(args.pilot / "track_points.csv.gz")
    tracks = pd.read_csv(args.pilot / "tracks.csv")
    gaps = track_gaps(points)
    events = pick_events(gaps, tracks, args.n_each, args.min_duration_s, args.seed)
    print(f"gaps {len(gaps)}; chosen {events['kind'].value_counts().to_dict()}", flush=True)

    # =========================================================
    # DECODE AND DRAW
    # =========================================================
    need = sorted({f for _, ev in events.iterrows() for f in tile_frames(int(ev.f0), int(ev.f1))})
    imgs = decode_frames(args.video, need)
    print(f"decoded {len(imgs)} frames", flush=True)
    events["sheet"], events["row"] = "", 0
    for kind in KINDS:
        idx = events.index[events["kind"] == kind].tolist()
        for s in range(0, len(idx), args.per_sheet):
            part = idx[s:s + args.per_sheet]
            name = f"{kind}_{s // args.per_sheet + 1:02d}.jpg"
            rows = [event_row(events.loc[i], points, imgs) for i in part]
            labels = [f"track {int(events.at[i, 'track'])}\n{kind} gap {int(events.at[i, 'missing'])} fr\n"
                      f"f{int(events.at[i, 'f0'])} -> f{int(events.at[i, 'f1'])}\n"
                      f"jump {np.hypot(events.at[i, 'x1'] - events.at[i, 'x0'], events.at[i, 'y1'] - events.at[i, 'y0']):.1f} px"
                      for i in part]
            write_sheet(args.out / name, rows, labels)
            events.loc[part, "sheet"] = name
            events.loc[part, "row"] = range(1, len(part) + 1)

    # =========================================================
    # RECORD
    # =========================================================
    events["verdict"], events["notes"] = "", ""
    events.to_csv(args.out / "events.csv", index=False)
    (args.out / "PARAMS.json").write_text(json.dumps(
        {"pilot": str(args.pilot), "video": str(args.video), "n_each": args.n_each,
         "min_duration_s": args.min_duration_s, "seed": args.seed, "fill_missing": [FILL_MIN, FILL_MAX],
         "burrow_missing_min": BURROW_MIN, "burrow_long_missing_min": BURROW_LONG, "context_frames": CONTEXT, "crop_px": CROP, "scale": SCALE,
         "n_gaps": int(len(gaps))}, indent=1))
    print("Done.", flush=True)
