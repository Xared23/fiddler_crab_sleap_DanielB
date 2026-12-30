#!/usr/bin/env python3

"""
Blind, stratified sample of female pilot tracks, with one picture strip per track for human labels.

This is step 1 of a vision-model (VLM) pass that keeps human checks
independent of any VLM (docs/handoff_v008/VLM_PLAN.md): people label a blind
sample first, and a VLM is later scored against those labels group by group.

- **Strata:** each camera's non-flicker tracks fall into exactly one pilot group
  (``male_overlap``, ``motionless``, ``weak``, or ``unflagged`` as a control).
  Each group is sampled evenly over equal time bins of the video, so early and
  late parts of both videos are represented. Flicker tracks (15 or fewer real
  detections) are left out because the pilot never sends them to review.
- **Blinding:** items get shuffled ids (``B001`` ...) across groups and cameras.
  A strip shows no group, flag, score, track number or camera. The key is
  written to ``_key/KEY.csv`` for scoring afterwards.
- **Strip:** a wide context tile (512 px, shown at half size) at the track's
  middle, then 128 px crops shown at 2x: one 15 frames before the track starts,
  8 spread over its real detections, and one 15 frames after it ends. Each
  crop is centred on the track; four neutral ticks mark the centre without
  covering the animal. The same strips are the input a VLM would see later.

Frames are decoded in one forward pass per video (a seek only for jumps), and
each frame is cropped and dropped at once, so memory stays bounded.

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
from typing import Dict, Iterator, List, Sequence, Tuple

# ----- numerics -----
import numpy as np
import pandas as pd

# ============================================================
# CONSTANTS
# ============================================================

FPS = 30000 / 1001
TIME_BASE = 1001                    # pts per frame at 1/30000 s
GROUPS = ("male_overlap", "motionless", "weak", "unflagged")
FLAG_COLUMNS = ("flicker", "motionless", "weak", "male_overlap")
N_TRACK_TILES = 8
CONTEXT_FRAMES = 15
CROP, SCALE = 128, 2
WIDE = 512                          # context crop, shown at CROP * SCALE
SEEK_JUMP = 90                      # decode forward through gaps shorter than this
COLS = 6
LABEL_COLUMNS = ("item_id", "image", "is_crab", "sex", "one_animal", "notes", "labeller")

# ============================================================
# SAMPLING
# ============================================================


def track_group(tracks: pd.DataFrame) -> pd.Series:
    """Pilot review group of each track (``None`` for flicker); the pilot's flags are exclusive."""
    assert set(FLAG_COLUMNS) <= set(tracks.columns), tracks.columns
    f = tracks[list(FLAG_COLUMNS)].astype(bool)
    assert not (f[["motionless", "weak", "male_overlap"]].sum(axis=1) > 1).any(), "pilot flags overlap"
    g = pd.Series("unflagged", index=tracks.index, dtype=object)
    for name in ("male_overlap", "motionless", "weak"):
        g[f[name]] = name
    g[f["flicker"]] = None
    return g


def stratified_sample(tracks: pd.DataFrame, n_per_group: int, n_bins: int, n_frames: int,
                      rng: np.random.Generator) -> pd.DataFrame:
    """Up to ``n_per_group`` tracks per group, spread evenly over ``n_bins`` start-time bins.

    Parameters
    ----------
    tracks : pd.DataFrame
        ``tracks.csv`` of one video.
    n_per_group : int
        Tracks per group (fewer if the group is smaller).
    n_bins : int
        Equal time bins over ``[0, n_frames)`` by track start.
    n_frames : int
        Video length in frames.
    rng : np.random.Generator
        Sampling generator.

    Returns
    -------
    pd.DataFrame
        The chosen rows of ``tracks`` with ``group`` and ``time_bin`` columns.
    """
    assert n_per_group >= 1 and n_bins >= 1 and n_frames >= 1, (n_per_group, n_bins, n_frames)
    t = tracks.assign(group=track_group(tracks), time_bin=np.minimum(tracks["start"] * n_bins // n_frames,
                                                                     n_bins - 1))
    out = []
    for g in GROUPS:
        pool = t[t["group"] == g]
        quota = np.full(n_bins, n_per_group // n_bins) + (np.arange(n_bins) < n_per_group % n_bins)
        take = []
        for b in rng.permutation(n_bins):
            ids = pool.index[pool["time_bin"] == b].to_numpy()
            take += list(rng.choice(ids, size=min(quota[b], len(ids)), replace=False))
        rest = pool.index.difference(take).to_numpy()
        short = min(n_per_group - len(take), len(rest))
        take += list(rng.choice(rest, size=short, replace=False)) if short > 0 else []
        out.append(t.loc[sorted(take)])
    s = pd.concat(out)
    assert s.index.is_unique and s["group"].notna().all(), "sample repeats a track or includes flicker"
    return s


def blind_ids(n: int, rng: np.random.Generator) -> List[str]:
    """``n`` item ids ``B001``... in random order."""
    assert n >= 1, n
    width = max(3, len(str(n)))
    ids = [f"B{i + 1:0{width}d}" for i in rng.permutation(n)]
    assert len(set(ids)) == n, "ids collide"
    return ids


def tile_plan(real: pd.DataFrame, n_frames: int) -> List[Tuple[int, float, float, str]]:
    """``(frame, x, y, label)`` for one track: before, ``N_TRACK_TILES`` spread, after.

    Parameters
    ----------
    real : pd.DataFrame
        The track's real detections ``frame, x, y``.
    n_frames : int
        Video length (frames are clamped to ``[0, n_frames)``).

    Returns
    -------
    List[Tuple[int, float, float, str]]
        Tiles in time order; labels give seconds from the track's first detection.
    """
    r = real.sort_values("frame")
    assert len(r) >= 1 and n_frames >= 1, (len(r), n_frames)
    f, xy = r["frame"].to_numpy(), r[["x", "y"]].to_numpy(float)
    pick = np.unique(np.linspace(0, len(r) - 1, min(N_TRACK_TILES, len(r))).round().astype(int))
    plan = [(max(int(f[0]) - CONTEXT_FRAMES, 0), xy[0, 0], xy[0, 1], "before")]
    plan += [(int(f[i]), xy[i, 0], xy[i, 1], f"t={(f[i] - f[0]) / FPS:+.1f}s") for i in pick]
    plan.append((min(int(f[-1]) + CONTEXT_FRAMES, n_frames - 1), xy[-1, 0], xy[-1, 1], "after"))
    assert all(0 <= p[0] < n_frames for p in plan), plan
    return plan

# ============================================================
# DRAWING
# ============================================================


def crop(rgb: np.ndarray, centre: Tuple[float, float], size: int) -> np.ndarray:
    """``size`` x ``size`` crop centred on ``centre``, padded grey outside the frame."""
    assert rgb.ndim == 3 and size >= 1, (rgb.shape, size)
    assert np.isfinite(centre).all(), centre
    h, w = rgb.shape[:2]
    x0, y0 = int(round(centre[0])) - size // 2, int(round(centre[1])) - size // 2
    c = np.full((size, size, 3), 40, np.uint8)
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x0 + size, w), min(y0 + size, h)
    if sx1 > sx0 and sy1 > sy0:
        c[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = rgb[sy0:sy1, sx0:sx1]
    return c


def track_tile(rgb: np.ndarray, centre: Tuple[float, float], label: str) -> np.ndarray:
    """A ``CROP`` px crop at 2x (BGR) with centre ticks and a time label."""
    import cv2
    side = CROP * SCALE
    t = cv2.cvtColor(cv2.resize(crop(rgb, centre, CROP), (side, side), interpolation=cv2.INTER_CUBIC),
                     cv2.COLOR_RGB2BGR)
    m = side // 2
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):   # ticks from 22 to 34 px out (11-17 px native)
        cv2.line(t, (m + 22 * dx, m + 22 * dy), (m + 34 * dx, m + 34 * dy), (0, 255, 255), 2)
    cv2.putText(t, label, (4, side - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    assert t.shape == (side, side, 3), t.shape
    return t


def wide_tile(rgb: np.ndarray, centre: Tuple[float, float]) -> np.ndarray:
    """A ``WIDE`` px context crop shown at ``CROP * SCALE`` with the track crop outlined."""
    import cv2
    side = CROP * SCALE
    t = cv2.cvtColor(cv2.resize(crop(rgb, centre, WIDE), (side, side), interpolation=cv2.INTER_AREA),
                     cv2.COLOR_RGB2BGR)
    half = CROP * side // WIDE // 2
    cv2.rectangle(t, (side // 2 - half, side // 2 - half), (side // 2 + half, side // 2 + half), (0, 255, 255), 1)
    cv2.putText(t, "context", (4, side - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    assert t.shape == (side, side, 3), t.shape
    return t


def write_strip(path: Path, tiles: List[np.ndarray], header: str) -> None:
    """Tiles in rows of ``COLS`` under a one-line header; JPEG."""
    import cv2
    assert tiles and all(t.shape == tiles[0].shape for t in tiles), "tiles must share a shape"
    side, head = tiles[0].shape[0], 36
    rows = -(-len(tiles) // COLS)
    sheet = np.full((head + rows * (side + 4), COLS * (side + 4), 3), 25, np.uint8)
    cv2.putText(sheet, header, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (235, 235, 235), 1, cv2.LINE_AA)
    for i, t in enumerate(tiles):
        y, x = head + (i // COLS) * (side + 4), (i % COLS) * (side + 4)
        sheet[y:y + side, x:x + side] = t
    cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    assert path.is_file(), f"not written: {path}"

# ============================================================
# VIDEO
# ============================================================


def iter_frames(video: Path, frames: Sequence[int]) -> Iterator[Tuple[int, np.ndarray]]:
    """Yield ``(frame, rgb)`` for sorted unique ``frames``, seeking only across long jumps."""
    import av
    want = list(frames)
    assert video.is_file(), f"missing video {video}"
    assert want == sorted(set(want)) and want[0] >= 0, "frames must be sorted, unique, >= 0"
    with av.open(str(video)) as c:
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        assert s.time_base is not None and s.time_base.denominator == 30000, s.time_base
        it, cur = None, -1
        for f in want:
            if it is None or f - cur > SEEK_JUMP:
                c.seek(f * TIME_BASE, stream=s, backward=True, any_frame=False)
                it, cur = c.decode(s), -1
            fr = None
            for fr in it:
                cur = fr.pts // TIME_BASE
                if cur >= f:
                    break
            assert fr is not None and cur == f, f"could not decode frame {f} (got {cur})"
            yield f, fr.to_ndarray(format="rgb24")


def render_camera(video: Path, items: pd.DataFrame, plans: Dict[str, list], wide: Dict[str, tuple],
                  out_dir: Path) -> None:
    """Decode each needed frame once and write every item's strip for one video."""
    need: Dict[int, List[Tuple[str, int, float, float, str]]] = {}
    for iid in items["item_id"]:
        for k, (f, x, y, lab) in enumerate(plans[iid]):
            need.setdefault(f, []).append((iid, k + 1, x, y, lab))
        f, x, y = wide[iid]
        need.setdefault(f, []).append((iid, 0, x, y, "context"))
    tiles: Dict[str, Dict[int, np.ndarray]] = {iid: {} for iid in items["item_id"]}
    for f, rgb in iter_frames(video, sorted(need)):
        for iid, k, x, y, lab in need[f]:
            tiles[iid][k] = wide_tile(rgb, (x, y)) if k == 0 else track_tile(rgb, (x, y), lab)
    for r in items.itertuples():
        iid = str(r.item_id)
        t = tiles[iid]
        assert len(t) == len(plans[iid]) + 1, f"missing tiles for {iid}"
        write_strip(out_dir / f"{r.item_id}.jpg", [t[k] for k in sorted(t)],
                    f"{r.item_id}   duration {r.duration_s:.1f} s   (crops follow the track; ticks mark it)")

# ============================================================
# __main__
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(prog="crab review blind-sample", description=__doc__.split("\n\n")[0])

    # ----- required -----
    parser.add_argument("--run", nargs=3, action="append", required=True, metavar=("NAME", "PILOT", "VIDEO"),
                        help="one per camera: name, pilot folder, video")
    parser.add_argument("--out", type=Path, required=True)

    # ----- optional -----
    parser.add_argument("--n-per-group", type=int, default=50)
    parser.add_argument("--n-bins", type=int, default=5)
    parser.add_argument("--n-frames", type=int, default=28800)
    parser.add_argument("--seed", type=int, default=0)

    args = parser.parse_args()
    assert not (args.out / "labels.csv").exists(), f"{args.out} already has labels.csv; refusing to overwrite"
    (args.out / "items").mkdir(parents=True, exist_ok=True)
    (args.out / "_key").mkdir(exist_ok=True)
    rng = np.random.default_rng(args.seed)

    # =========================================================
    # SAMPLE AND BLIND
    # =========================================================
    picks: List[pd.DataFrame] = []
    for name, pilot, video in args.run:
        tr = pd.read_csv(Path(pilot) / "tracks.csv")
        picks.append(stratified_sample(tr, args.n_per_group, args.n_bins, args.n_frames, rng).assign(
            camera=name, pilot=pilot, video=video))
        print(f"{name}: {picks[-1]['group'].value_counts().to_dict()}", flush=True)
    key = pd.concat(picks, ignore_index=True)
    key.insert(0, "item_id", blind_ids(len(key), rng))
    key = key.sort_values("item_id").reset_index(drop=True)

    # =========================================================
    # DRAW
    # =========================================================
    for (name, pilot, video), part in zip(args.run, [key[key["camera"] == r[0]] for r in args.run]):
        pts = pd.read_csv(Path(pilot) / "track_points.csv.gz", usecols=["track", "frame", "x", "y", "kind"])
        pts = pts[(pts["kind"] == "real") & pts["track"].isin(part["track"])]
        by = {t: g for t, g in pts.groupby("track")}
        plans = {r.item_id: tile_plan(by[r.track], args.n_frames) for r in part.itertuples()}
        wide = {iid: plans[iid][1 + (len(plans[iid]) - 2) // 2][:3] for iid in plans}
        render_camera(Path(video), part, plans, wide, args.out / "items")
        print(f"{name}: wrote {len(part)} strips", flush=True)

    # =========================================================
    # RECORD
    # =========================================================
    labels = pd.DataFrame({"item_id": key["item_id"], "image": "items/" + key["item_id"] + ".jpg"})
    for col in LABEL_COLUMNS[2:]:
        labels[col] = ""
    labels.to_csv(args.out / "labels.csv", index=False)
    key.to_csv(args.out / "_key" / "KEY.csv", index=False)
    (args.out / "_key" / "PARAMS.json").write_text(json.dumps(
        {"runs": args.run, "n_per_group": args.n_per_group, "n_bins": args.n_bins, "n_frames": args.n_frames,
         "seed": args.seed, "groups": GROUPS, "n_track_tiles": N_TRACK_TILES, "context_frames": CONTEXT_FRAMES,
         "crop_px": CROP, "scale": SCALE, "wide_px": WIDE}, indent=1))
    print("Done.", flush=True)
