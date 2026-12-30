#!/usr/bin/env python3

"""
Figures comparing male and female tracks before and after gap bridging (`crab analyze track-figures`).

Reads a `crab run` output that has, per camera, the male chain
(``male_tracklets`` -> ``male_bridge``) and the female chain
(``female_obs`` -> ``female_bridge``) on the same frames, and writes:

- ``durations.png``: how long tracks last (seconds), per camera; tracks per
  duration bin, and the share of tracked detections in tracks at least that long;
- ``tracks_on_video_<camera>.png``: every track in one crop of the video drawn
  over the middle frame of the window, one colour per track, before vs after;
- ``tracks_over_time_<camera>.png``: the same tracks as a timeline, one row per
  track, with the frames bridging filled in black;
- ``bridging_effect.png``: the gap lengths bridging closed, how many tracklets
  each trajectory joins, and links made per minute;
- ``track_figures_summary.csv``: the numbers behind them.

Males are blue and females red throughout; before bridging is dashed, after
solid. "Before" is the tracker's tracklets (male body-first; female pilot
tracks cut at every fill and burrow join), "after" the S1 trajectories.

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

# ----- numerics -----
import numpy as np
import pandas as pd

# ----- plotting -----
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

# ----- local modules -----
from fiddler_crab.analysis.durations import (  # noqa: E402
    spans_from_observations, spans_from_trajectories, weighted_survival)
from fiddler_crab.pipeline.config import Camera, RunConfig  # noqa: E402

# ============================================================
# CONSTANTS
# ============================================================

FPS = 30000 / 1001                     # the cameras' frame rate
SEXES = ("male", "female")
COLOR = {"male": "#1f4e9c", "female": "#c0392b"}
LABEL = {"male": "Males", "female": "Females"}
STYLE = {"before": "--", "after": "-"}
LONG_S = 10.0                          # "long track" threshold for the summary, seconds
CROP = (1600, 900)                     # map crop, px (16:9)
CROP_BIN = 50                          # px per bin when choosing the crop
RC: Dict[str, Any] = {"font.family": "serif", "mathtext.fontset": "cm", "font.size": 14, "axes.linewidth": 1.0,
      "xtick.direction": "in", "ytick.direction": "in", "xtick.top": False, "ytick.right": False}

# ============================================================
# LOADING
# ============================================================


@dataclass(frozen=True)
class Chain:
    """One camera and sex: spans (``span``, ``weight``) and points before and after bridging, and the links."""

    spans_before: pd.DataFrame
    spans_after: pd.DataFrame
    points_before: pd.DataFrame
    points_after: pd.DataFrame
    gaps: np.ndarray            # gap_frames of every link made
    pieces: np.ndarray          # tracklets per trajectory

    def spans(self, kind: str) -> pd.DataFrame:
        assert kind in ("before", "after"), kind
        return self.spans_before if kind == "before" else self.spans_after

    def points(self, kind: str) -> pd.DataFrame:
        assert kind in ("before", "after"), kind
        return self.points_before if kind == "before" else self.points_after


def chain_dirs(config: RunConfig, cam: Camera, sex: str) -> Tuple[Path, Path]:
    """The observation table before bridging and the bridging folder of one camera and sex."""
    assert sex in SEXES, sex
    root = config.output_root / cam.video_id
    before = root / ("male_tracklets" if sex == "male" else "female_obs") / "observations.parquet"
    bridge = root / f"{sex}_bridge"
    for path in (before, bridge / "trajectories.parquet", bridge / "links.parquet"):
        assert path.exists(), f"missing {path}: run `crab run` on the run file first"
    return before, bridge


def points_before(path: Path) -> pd.DataFrame:
    """``track, frame, x, y`` of every tracked detection before bridging."""
    obs = pd.read_parquet(path, columns=["tracklet_id", "frame", "body_x", "body_y"])
    obs = obs[obs["tracklet_id"].notna()]
    assert len(obs) > 0, f"no tracked detections in {path}"
    out = obs.rename(columns={"tracklet_id": "track", "body_x": "x", "body_y": "y"})
    return out.sort_values(["track", "frame"]).reset_index(drop=True)


def points_after(bridge: Path) -> pd.DataFrame:
    """``track, frame, x, y, filled`` of every trajectory row; ``filled`` marks frames bridging made up."""
    obs = pd.read_parquet(bridge / "observations.parquet",
                          columns=["trajectory_id", "frame", "body_x", "body_y", "source"])
    obs = obs[obs["trajectory_id"].notna()]
    assert len(obs) > 0, f"no trajectories in {bridge}"
    out = pd.DataFrame({"track": obs["trajectory_id"], "frame": obs["frame"], "x": obs["body_x"],
                        "y": obs["body_y"], "filled": obs["source"].ne("observed")})
    out = out.sort_values(["track", "frame"]).reset_index(drop=True)
    assert not out.duplicated(["track", "frame"]).any(), "a trajectory has two rows in one frame"
    return out


def load_chains(config: RunConfig) -> Dict[Tuple[str, str], Chain]:
    """A ``Chain`` per (camera, sex)."""
    data: Dict[Tuple[str, str], Chain] = {}
    for cam in config.cameras:
        for sex in SEXES:
            before, bridge = chain_dirs(config, cam, sex)
            links = pd.read_parquet(bridge / "links.parquet", columns=["gap_frames", "decision"])
            traj = pd.read_parquet(bridge / "trajectories.parquet", columns=["n_tracklets"])
            item = Chain(spans_from_observations(before), spans_from_trajectories(bridge / "trajectories.parquet"),
                         points_before(before), points_after(bridge),
                         links.loc[links["decision"] == "linked", "gap_frames"].to_numpy(),
                         traj["n_tracklets"].to_numpy())
            d_b, d_a = item.spans_before["weight"].sum(), item.spans_after["weight"].sum()
            assert d_b == d_a, f"{cam.video_id} {sex}: detections {d_b} before, {d_a} after"
            data[(cam.video_id, sex)] = item
    assert data, "the run has no cameras"
    return data

# ============================================================
# SUMMARY
# ============================================================


def summary_rows(data: Dict[Tuple[str, str], Chain], n_frames: int) -> pd.DataFrame:
    """One row per camera and sex: counts, durations in seconds, long-track shares, link rate."""
    assert n_frames > 0, n_frames
    minutes = n_frames / FPS / 60
    rows = []
    for (cid, sex), item in data.items():
        row: Dict[str, object] = {"camera": cid, "sex": sex, "window_s": round(n_frames / FPS, 2)}
        for kind in ("before", "after"):
            d = item.spans(kind)
            share = weighted_survival(d["span"].to_numpy(), d["weight"].to_numpy(), np.array([LONG_S * FPS]))[0]
            row.update({f"tracks_{kind}": len(d), f"median_s_{kind}": round(float(np.median(d["span"])) / FPS, 3),
                        f"share_detections_ge_{LONG_S:g}s_{kind}": round(float(share), 4)})
        gaps = item.gaps
        row.update({"detections": int(item.spans_before["weight"].sum()),
                    "links": len(gaps), "links_per_min": round(len(gaps) / minutes, 1),
                    "median_gap_s": round(float(np.median(gaps)) / FPS, 3) if len(gaps) else float("nan")})
        rows.append(row)
    out = pd.DataFrame(rows)
    assert len(out) == len(data)
    return out

# ============================================================
# FIGURE 1: DURATIONS
# ============================================================


def draw_durations(data: Dict[Tuple[str, str], Chain], cameras: List[str], n_frames: int,
                   path: Path, dpi: int) -> None:
    """Tracks per duration bin (top) and share of detections in tracks >= L (bottom), one column per camera."""
    assert cameras and n_frames > 1, (cameras, n_frames)
    edges = np.unique(np.round(np.geomspace(1, n_frames + 1, 22)))
    grid = np.arange(1, n_frames + 1)
    fig, axes = plt.subplots(2, len(cameras), figsize=(5.0 * len(cameras), 7.2), sharex=True, sharey="row",
                             squeeze=False)
    for c, cid in enumerate(cameras):
        top, bottom = axes[0, c], axes[1, c]
        for sex in SEXES:
            for kind in ("before", "after"):
                d = data[(cid, sex)].spans(kind)
                counts, _ = np.histogram(d["span"], bins=edges)
                label = f"{LABEL[sex]}, {kind} bridging"
                top.stairs(np.where(counts > 0, counts, np.nan), edges / FPS, color=COLOR[sex], lw=2.0,
                           ls=STYLE[kind], label=label)
                share = weighted_survival(d["span"].to_numpy(), d["weight"].to_numpy(), grid)
                bottom.plot(grid / FPS, share, color=COLOR[sex], lw=2.0, ls=STYLE[kind])
        top.set_title(cid.replace("Crab_Cam_", "Camera ").replace("_", "."))
        bottom.set_xlabel(r"Track Duration, $L$ (s)")
    for ax in axes.flat:
        ax.set_xscale("log")
        ax.set_xlim(1 / FPS, n_frames / FPS)
    axes[0, 0].set_yscale("log")
    axes[0, 0].set_ylabel("Tracks per Bin")
    axes[1, 0].set_ylabel(r"Detections in Tracks $\geq L$")
    axes[1, 0].set_ylim(0.0, 1.02)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.0), frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)

# ============================================================
# FIGURES 2 AND 3: ONE CROP OF ONE CAMERA
# ============================================================


def choose_crop(after: Dict[str, pd.DataFrame], size: Tuple[int, int], crop: Tuple[int, int] = CROP
                ) -> Tuple[int, int, int, int]:
    """The ``crop``-sized window (x0, y0, x1, y1) where both sexes are densest (the smaller share is largest).

    Positions are binned at ``CROP_BIN`` px (finer for a crop under 8 bins
    across), so the window moves in steps of one bin.
    """
    width, height = size
    assert 0 < crop[0] <= width and 0 < crop[1] <= height, (crop, size)
    step = max(1, min(CROP_BIN, min(crop) // 8))
    nx, ny = width // step, height // step
    kx, ky = crop[0] // step, crop[1] // step
    shares = []
    for sex in SEXES:
        p = after[sex]
        h, _, _ = np.histogram2d(p["x"], p["y"], bins=(nx, ny), range=((0, nx * step), (0, ny * step)))
        c = np.pad(h.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        window = c[kx:, ky:] - c[:-kx, ky:] - c[kx:, :-ky] + c[:-kx, :-ky]
        shares.append(window / max(h.sum(), 1.0))
    score = np.minimum(*shares)
    i, j = np.unravel_index(int(np.argmax(score)), score.shape)
    box = (int(i) * step, int(j) * step, int(i) * step + crop[0], int(j) * step + crop[1])
    assert box[2] <= width and box[3] <= height, box
    return box


def in_box(points: pd.DataFrame, box: Tuple[int, int, int, int]) -> pd.DataFrame:
    """Every row of the tracks that have at least one point inside ``box``."""
    x0, y0, x1, y1 = box
    inside = points["x"].between(x0, x1) & points["y"].between(y0, y1)
    keep = points.loc[inside, "track"].unique()
    out = points[points["track"].isin(keep)]
    assert out["track"].nunique() == len(keep)
    return out


def track_colours(n: int, seed: int = 7) -> np.ndarray:
    """``n`` vivid colours in a fixed shuffled order, so neighbouring tracks differ.

    The colour map has 256 entries: beyond 256 tracks, colours repeat.
    """
    assert n >= 0, n
    rng = np.random.default_rng(seed)
    hues = matplotlib.colormaps["hsv"](np.linspace(0.0, 1.0, max(n, 1), endpoint=False))
    return hues[rng.permutation(max(n, 1))][:n]


def _paths(points: pd.DataFrame) -> List[np.ndarray]:
    """One (x, y) polyline per track, split wherever the track skips a frame."""
    out = []
    for _, g in points.groupby("track", sort=False):
        f = g["frame"].to_numpy()
        xy = g[["x", "y"]].to_numpy()
        for piece in np.split(np.arange(len(f)), np.flatnonzero(np.diff(f) != 1) + 1):
            if len(piece) > 1:
                out.append(xy[piece])
    return out


def draw_map(sel: Dict[Tuple[str, str], pd.DataFrame], image: np.ndarray, box: Tuple[int, int, int, int],
             title: str, path: Path, dpi: int) -> None:
    """2 x 2 panels (rows: sex; columns: before, after) of tracks over a dimmed video crop."""
    x0, y0, x1, y1 = box
    assert image.ndim == 3 and image.shape[0] >= y1 and image.shape[1] >= x1, (image.shape, box)
    crop = image[y0:y1, x0:x1].mean(axis=2) / 255.0
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 6.9), layout="constrained")
    for r, sex in enumerate(SEXES):
        for c, kind in enumerate(("before", "after")):
            ax, points = axes[r, c], sel[(sex, kind)]
            ax.imshow(0.15 + 0.55 * crop, cmap="gray", vmin=0, vmax=1, extent=(x0, x1, y1, y0))
            lines = _paths(points)
            ax.add_collection(LineCollection(lines, colors=track_colours(len(lines)), linewidths=0.9))
            ends = points.groupby("track")[["x", "y"]].agg(["first", "last"])
            ax.scatter(np.r_[ends[("x", "first")], ends[("x", "last")]], np.r_[ends[("y", "first")], ends[("y", "last")]],
                       s=1.5, c="white", linewidths=0, zorder=3)
            ax.set_xlim(x0, x1)
            ax.set_ylim(y1, y0)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"{LABEL[sex]}, {kind} bridging ({points['track'].nunique():,} tracks)", fontsize=13)
    fig.suptitle(title + "; white dots: track starts and ends", fontsize=14)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _runs(points: pd.DataFrame, rank: Dict[str, int], filled: bool) -> List[np.ndarray]:
    """Horizontal segments (time in s, row) of contiguous frames whose ``filled`` flag equals ``filled``."""
    segs = []
    flags = points["filled"] if "filled" in points else pd.Series(False, index=points.index)
    for track, g in points.assign(_f=flags).groupby("track", sort=False):
        f, k = g["frame"].to_numpy(), g["_f"].to_numpy()
        breaks = np.flatnonzero((np.diff(f) != 1) | (np.diff(k) != 0)) + 1
        for piece in np.split(np.arange(len(f)), breaks):
            if len(piece) and bool(k[piece[0]]) == filled:
                y = rank[str(track)]
                segs.append(np.array([[f[piece[0]] / FPS, y], [(f[piece[-1]] + 1) / FPS, y]]))
    return segs


def draw_timeline(sel: Dict[Tuple[str, str], pd.DataFrame], start: int, title: str, path: Path, dpi: int) -> None:
    """2 x 2 panels of track rows over time; after bridging, filled frames are black."""
    assert sel, "nothing to draw"
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 7.0), sharex=True)
    for r, sex in enumerate(SEXES):
        for c, kind in enumerate(("before", "after")):
            ax, points = axes[r, c], sel[(sex, kind)].assign(frame=lambda d: d["frame"] - start)
            first = points.groupby("track")["frame"].min().sort_values(kind="stable")
            rank = {str(t): i for i, t in enumerate(first.index)}
            ax.add_collection(LineCollection(_runs(points, rank, False), colors=COLOR[sex], linewidths=1.0))
            ax.add_collection(LineCollection(_runs(points, rank, True), colors="black", linewidths=1.0))
            ax.set_ylim(sel[(sex, "before")]["track"].nunique(), -1)
            ax.set_title(f"{LABEL[sex]}, {kind} bridging ({len(rank):,} tracks)", fontsize=13)
            if c == 0:
                ax.set_ylabel("Track (by start)")
            if r == 1:
                ax.set_xlabel(r"Time, $t$ (s)")
    for ax in axes.flat:
        ax.set_xlim(0, max(float(p["frame"].max() - start + 1) for p in sel.values()) / FPS)
    handles = [plt.Line2D([], [], color=COLOR["male"], lw=2.0), plt.Line2D([], [], color=COLOR["female"], lw=2.0),
               plt.Line2D([], [], color="black", lw=2.0)]
    fig.legend(handles, ["Detected (males)", "Detected (females)", "Filled by bridging"], loc="upper center",
               ncol=3, bbox_to_anchor=(0.5, 0.0), frameon=False)
    fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    fig.align_ylabels(axes[:, 0])
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)

# ============================================================
# FIGURE 4: WHAT BRIDGING DID
# ============================================================


def draw_effect(data: Dict[Tuple[str, str], Chain], cameras: List[str], summary: pd.DataFrame,
                path: Path, dpi: int) -> None:
    """Linked gap lengths (frames), tracklets per trajectory, and tracks before vs after, males vs females."""
    assert len(cameras) <= 2, "two line styles: one per camera"
    cam_style = dict(zip(cameras, ["-", "--"]))
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 3.9))
    gap_edges = np.arange(0.5, 31.5, 1.0)
    for (cid, sex), item in data.items():
        label = f"{LABEL[sex]}, {cid.replace('Crab_Cam_', 'camera ').replace('_', '.')}"
        gaps = item.gaps
        counts, _ = np.histogram(gaps, bins=gap_edges)
        axes[0].stairs(counts / max(len(gaps), 1), gap_edges, color=COLOR[sex], lw=2.0,
                       ls=cam_style[cid], label=label)
        pieces = np.sort(item.pieces)
        k = np.arange(1, pieces.max() + 1)
        axes[1].step(k, 1.0 - np.searchsorted(pieces, k, side="left") / len(pieces), where="post",
                     color=COLOR[sex], lw=2.0, ls=cam_style[cid])
    axes[0].set_xlabel(r"Gap Closed, $g$ (frames)")
    axes[0].set_ylabel("Share of Links")
    axes[0].set_xlim(0, 31)
    axes[0].set_ylim(0, None)
    axes[1].set(xscale="log", yscale="log", xlabel=r"Tracklets Joined, $k$", ylabel=r"Trajectories $\geq k$")
    width = 0.2
    rows = {(str(r["camera"]), str(r["sex"])): r for r in summary.to_dict("records")}
    for s, sex in enumerate(SEXES):
        for b, kind in enumerate(("before", "after")):
            x = np.arange(len(cameras)) + (2 * s + b - 1.5) * width
            vals = [int(rows[(cid, sex)][f"tracks_{kind}"]) for cid in cameras]
            axes[2].bar(x, vals, width, color=COLOR[sex], alpha=0.35 if kind == "before" else 1.0)
            if kind == "after":
                for xi, cid, v in zip(x, cameras, vals):
                    fold = int(rows[(cid, sex)]["tracks_before"]) / v
                    axes[2].text(xi, v, rf"$\times${fold:.1f}", ha="center", va="bottom", fontsize=11)
    axes[2].set_xticks(np.arange(len(cameras)),
                       [c.replace("Crab_Cam_", "Camera ").replace("_", ".") for c in cameras])
    axes[2].set_ylabel("Tracks (faint: before)")
    axes[2].tick_params(axis="x", length=0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.0), frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)

# ============================================================
# __main__
# ============================================================


if __name__ == "__main__":

    from fiddler_crab.pipeline.config import load_run
    from fiddler_crab.review.identity_sheets import decode_frames

    parser = argparse.ArgumentParser(prog="crab analyze track-figures", description=__doc__.split("\n\n")[0])

    # ----- required -----
    parser.add_argument("config", type=Path, help="the run file whose outputs to plot")
    parser.add_argument("--out", type=Path, required=True, help="folder for the PNGs and the summary CSV")

    # ----- optional -----
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument("--crop", type=int, nargs=2, default=list(CROP), metavar=("W", "H"),
                        help="size of the map and timeline crop, px")

    args = parser.parse_args()

    # =========================================================
    # LOAD
    # =========================================================
    run = load_run(args.config)
    frames = {cam.frames for cam in run.cameras}
    assert len(frames) == 1, f"cameras cover different frames: {frames}"
    (start, stop), = frames
    camera_ids = [cam.video_id for cam in run.cameras]
    chains = load_chains(run)
    args.out.mkdir(parents=True, exist_ok=True)
    plt.style.use(RC)

    # =========================================================
    # SUMMARY AND RUN-WIDE FIGURES
    # =========================================================
    table = summary_rows(chains, stop - start)
    table.to_csv(args.out / "track_figures_summary.csv", index=False)
    draw_durations(chains, camera_ids, stop - start, args.out / "durations.png", args.dpi)
    draw_effect(chains, camera_ids, table, args.out / "bridging_effect.png", args.dpi)

    # =========================================================
    # PER-CAMERA MAP AND TIMELINE
    # =========================================================
    for cam in run.cameras:
        assert cam.video is not None and cam.size is not None, f"{cam.video_id}: needs `video` and `size`"
        after_points = {sex: chains[(cam.video_id, sex)].points_after for sex in SEXES}
        crop_box = choose_crop(after_points, cam.size, (args.crop[0], args.crop[1]))
        chosen = {(sex, kind): in_box(chains[(cam.video_id, sex)].points(kind), crop_box)
                  for sex in SEXES for kind in ("before", "after")}
        middle = (start + stop) // 2
        frame_rgb = decode_frames(cam.video, [middle])[middle]
        name = cam.video_id.replace("Crab_Cam_", "Camera ").replace("_", ".")
        span = f"{name}, x {crop_box[0]}-{crop_box[2]}, y {crop_box[1]}-{crop_box[3]} px, frames {start}-{stop - 1}"
        draw_map(chosen, frame_rgb, crop_box, span, args.out / f"tracks_on_video_{cam.video_id}.png", args.dpi)
        draw_timeline(chosen, start, span, args.out / f"tracks_over_time_{cam.video_id}.png", args.dpi)
        print(f"{cam.video_id}: crop {crop_box}", flush=True)

    print(table.to_string(index=False), flush=True)
    print(f"wrote {args.out}", flush=True)
