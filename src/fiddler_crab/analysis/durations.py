#!/usr/bin/env python3

"""
Plot tracklet durations for males and females, before and after gap bridging.

Three panels (columns), each a 2,000-frame window bridged with the default
learned scorer (S1 at p >= 0.5, max gap 30):

- males, Crab_Cam_2_2 v007 demo (frames 13410-15409): body-first tracklets
  before, ``logs/gap_default_v007/demo_2000`` trajectories after;
- females, Crab_Cam_2_2 and Crab_Cam_2_3 (frames 20400-22399): unbroken runs
  of the frozen pilot's tracks before (``crab tracklets female-obs``), the
  ``s1_male`` run of ``jobs/female_gap_bridging_v001.slurm`` after, and the
  pilot's own tracks as a reference.

Duration is the frame span, last frame minus first frame plus one. The top
row counts tracks per log-spaced duration bin. The bottom row gives the share
of observed detections that sit in tracks at least L frames long, so it shows
where the data go rather than how many pieces there are. A summary CSV with
the same numbers is written next to the figure.

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import argparse
from pathlib import Path
from typing import Dict, List, Mapping, Tuple

# ----- numerics -----
import numpy as np
import pandas as pd

# ----- plotting -----
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# ----- local modules -----
from fiddler_crab.paths import PROJECT_ROOT  # noqa: E402

# ============================================================
# CONSTANTS
# ============================================================

FGB = "logs/female_gap_bridging_v001"
PANELS = (
    {"title": "Males, Cam 2_2",
     "before": "demo/crab_cam2_2_middle_2000/observations.parquet",
     "after": "logs/gap_default_v007/demo_2000/trajectories.parquet",
     "pilot": None},
    {"title": "Females, Cam 2_2",
     "before": f"{FGB}/input/Crab_Cam_2_2/observations.parquet",
     "after": f"{FGB}/sweeps/Crab_Cam_2_2/s1_male/seed_0/max_gap_30/"
              "trajectories.parquet",
     "pilot": f"{FGB}/input/Crab_Cam_2_2/tracklets.csv"},
    {"title": "Females, Cam 2_3",
     "before": f"{FGB}/input/Crab_Cam_2_3/observations.parquet",
     "after": f"{FGB}/sweeps/Crab_Cam_2_3/s1_male/seed_0/max_gap_30/"
              "trajectories.parquet",
     "pilot": f"{FGB}/input/Crab_Cam_2_3/tracklets.csv"},
)
SERIES = (
    ("before", "Tracklets (before bridging)", "black", "-"),
    ("after", "Trajectories (after S1 bridging)", "#1f4e9c", "-"),
    ("pilot", "Pilot tracks (females only)", "#c0392b", "--"),
)
LONG_FRAMES = 300            # "long track" threshold reported in the summary
N_BINS = 22                  # log-spaced histogram bins over [1, window]

# ============================================================
# DURATIONS
# ============================================================


def spans_from_observations(path: Path) -> pd.DataFrame:
    """Frame span and detection count of every tracklet in an observation table."""
    obs = pd.read_parquet(path, columns=["tracklet_id", "frame"])
    obs = obs[obs["tracklet_id"].notna()]
    assert len(obs) > 0, f"no tracked rows in {path}"
    g = obs.groupby("tracklet_id")["frame"].agg(["min", "max", "size"])
    out = pd.DataFrame({"span": (g["max"] - g["min"] + 1).to_numpy(),
                        "weight": g["size"].to_numpy()})
    assert (out["span"] >= out["weight"]).all(), "tracklet has duplicate frames"
    return out


def spans_from_trajectories(path: Path) -> pd.DataFrame:
    """Frame span and observed-detection count of every bridged trajectory."""
    t = pd.read_parquet(path, columns=["start_frame", "end_frame", "n_observed"])
    assert len(t) > 0, f"no trajectories in {path}"
    out = pd.DataFrame({"span": (t["end_frame"] - t["start_frame"] + 1).to_numpy(),
                        "weight": t["n_observed"].to_numpy()})
    assert (out["span"] >= 1).all(), "trajectory ends before it starts"
    return out


def spans_from_pilot(path: Path) -> pd.DataFrame:
    """Frame span and detection count of every pilot track (all its runs)."""
    tl = pd.read_csv(path, usecols=["track", "start", "end", "n_frames"])
    assert len(tl) > 0, f"no tracklets in {path}"
    g = tl.groupby("track").agg(start=("start", "min"), end=("end", "max"),
                                n=("n_frames", "sum"))
    out = pd.DataFrame({"span": (g["end"] - g["start"] + 1).to_numpy(),
                        "weight": g["n"].to_numpy()})
    assert (out["span"] >= out["weight"]).all(), "pilot track overlaps itself"
    return out


def weighted_survival(span: np.ndarray, weight: np.ndarray,
                      grid: np.ndarray) -> np.ndarray:
    """Share of total weight in items whose span is at least each grid value."""
    span = np.asarray(span, dtype=float)
    weight = np.asarray(weight, dtype=float)
    assert span.shape == weight.shape and span.size > 0, "span/weight mismatch"
    assert (weight >= 0).all() and weight.sum() > 0, "weights must be positive"
    order = np.argsort(span)
    s, w = span[order], weight[order]
    tail = np.concatenate([np.cumsum(w[::-1])[::-1], [0.0]])
    idx = np.searchsorted(s, np.asarray(grid, dtype=float), side="left")
    return tail[idx] / tail[0]


def summarize(label: str, kind: str, d: pd.DataFrame) -> Dict[str, object]:
    """One summary row: counts, median span, long-track share."""
    assert {"span", "weight"} <= set(d.columns), d.columns
    assert len(d) > 0, f"empty series {label}/{kind}"
    long_share = weighted_survival(d["span"].to_numpy(), d["weight"].to_numpy(),
                                   np.array([LONG_FRAMES]))[0]
    return {"panel": label, "series": kind, "n_tracks": len(d),
            "detections": int(d["weight"].sum()),
            "median_span": float(np.median(d["span"])),
            "weighted_median_span": float(_weighted_median(d)),
            f"share_detections_ge_{LONG_FRAMES}": round(float(long_share), 4)}


def _weighted_median(d: pd.DataFrame) -> float:
    """Span at which half the detections sit in shorter tracks."""
    s = d.sort_values("span")
    c = np.cumsum(s["weight"].to_numpy()) / s["weight"].sum()
    assert c[-1] > 0.999, "cumulative weight does not reach one"
    return float(s["span"].to_numpy()[np.searchsorted(c, 0.5)])

# ============================================================
# PLOTTING
# ============================================================


def load_panel(root: Path, panel: Mapping[str, object]) -> Dict[str, pd.DataFrame]:
    """Duration tables for the series present in one panel."""
    assert panel["before"] and panel["after"], panel
    out = {"before": spans_from_observations(root / str(panel["before"])),
           "after": spans_from_trajectories(root / str(panel["after"]))}
    if panel["pilot"]:
        out["pilot"] = spans_from_pilot(root / str(panel["pilot"]))
    det_b, det_a = out["before"]["weight"].sum(), out["after"]["weight"].sum()
    assert det_a == det_b, f"{panel['title']}: detections {det_b} -> {det_a}"
    return out


def draw(data: List[Tuple[str, Dict[str, pd.DataFrame]]], xmax: float,
         out: Path, dpi: int) -> None:
    """Two-row, one-column-per-panel figure; shared legend below."""
    assert len(data) > 0 and xmax > 1, (len(data), xmax)
    edges = np.unique(np.round(np.geomspace(1, xmax + 1, N_BINS + 1)))
    grid = np.unique(np.round(np.geomspace(1, xmax, 400)))
    fig, axes = plt.subplots(2, len(data), figsize=(10.0, 6.0),
                             sharex=True, sharey="row", squeeze=False)
    for j, (title, series) in enumerate(data):
        top, bot = axes[0, j], axes[1, j]
        for key, label, color, ls in SERIES:
            if key not in series:
                continue
            d = series[key]
            counts, _ = np.histogram(d["span"], bins=edges)
            top.stairs(np.where(counts > 0, counts, np.nan), edges, color=color,
                       ls=ls, lw=2.0, baseline=None, label=label)
            surv = weighted_survival(d["span"].to_numpy(),
                                     d["weight"].to_numpy(), grid)
            bot.plot(grid, surv, color=color, ls=ls, lw=2.0)
        n_b, n_a = len(series["before"]), len(series["after"])
        top.set_title(title)
        top.text(0.97, 0.95, f"{n_b:,} $\\to$ {n_a:,}", transform=top.transAxes,
                 ha="right", va="top")
        bot.set_xlabel(r"Track Duration, $L$ (frames)")
    axes[0, 0].set_xscale("log")
    axes[0, 0].set_yscale("log")
    axes[0, 0].set_xlim(1, xmax)
    axes[1, 0].set_ylim(0.0, 1.02)
    axes[0, 0].set_ylabel("Tracks per Bin")
    axes[1, 0].set_ylabel("Detections in\n" r"Tracks $\geq L$")
    handles, labels = axes[0, len(data) - 1].get_legend_handles_labels()
    fig.tight_layout()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels),
               bbox_to_anchor=(0.5, 0.0), frameon=False)
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)

# ============================================================
# __main__
# ============================================================


if __name__ == "__main__":

    parser = argparse.ArgumentParser(prog="crab analyze durations", description=__doc__.splitlines()[2])

    # ----- optional -----
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT,
                        help="repository root the panel paths are relative to")
    parser.add_argument("--out", type=Path,
                        default=Path("docs/figures/tracklet_durations_gap_bridging"))
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument("--xmax", type=float, default=2000.0)
    parser.add_argument("--font-size", type=float, default=14.0)

    args = parser.parse_args()

    plt.rcParams.update({
        "font.family": "serif", "mathtext.fontset": "cm",
        "font.size": args.font_size, "axes.linewidth": 1.0,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": False, "ytick.right": False,
    })

    # =========================================================
    # LOAD DURATIONS
    # =========================================================
    out_png = args.root / args.out.with_suffix(".png")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    data = [(str(p["title"]), load_panel(args.root, p)) for p in PANELS]
    rows = [summarize(t, k, d) for t, s in data for k, d in s.items()]
    summary = pd.DataFrame(rows)
    summary.to_csv(out_png.with_suffix(".csv"), index=False)
    print(summary.to_string(index=False), flush=True)

    # =========================================================
    # PLOT
    # =========================================================
    draw(data, args.xmax, out_png, args.dpi)
    print(f"wrote {out_png}", flush=True)
