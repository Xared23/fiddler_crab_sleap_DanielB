#!/usr/bin/env python3

"""
Compare gap-bridging links on female tracklets with the links the pilot made.

Input tracklets come from ``crab tracklets female-obs``: each is one unbroken
run of real detections in a pilot track, so the pilot's own links are the
pairs (run r, run r+1) of the same track. A pilot link of at most 10 missing
frames is a straight-line fill; a longer one is a burrow join. This script
reads one or more ``crab bridge run`` output folders and counts, per run:

- **pilot links reproduced**: gap bridging linked the same two runs;
- **pilot links contradicted**: gap bridging linked either run to another;
- **pilot links left open**: neither run was linked to anything else;
- **new links**: gap bridging joined runs of two different pilot tracks,
  split by gap length and by the two tracks' pilot flags.

The pilot is not ground truth; agreement shows where the two linkers differ,
and the planted hold-out (``crab bridge sweep``) measures which is right.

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

# ----- numerics -----
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

# ============================================================
# CONSTANTS
# ============================================================

FLAGS = ("flicker", "motionless", "weak", "male_overlap")
PILOT_GAP_MAX = 10                       # pilot fill limit; longer pilot links are burrow joins
GAP_BINS = (0, 5, 10, 15, 30, 10 ** 9)   # missing-frame bins for new links: (lo, hi]

# ============================================================
# PILOT LINKS
# ============================================================


def pilot_links(tl: pd.DataFrame) -> pd.DataFrame:
    """Pairs of consecutive runs within each pilot track, with missing frames and class."""
    assert {"tracklet_id", "track", "run", "start", "end"} <= set(tl.columns), tl.columns
    t = tl.sort_values(["track", "run"]).reset_index(drop=True)
    nxt = t.groupby("track").shift(-1)
    ok = nxt["tracklet_id"].notna()
    out = pd.DataFrame({"tracklet_a": t.loc[ok, "tracklet_id"].to_numpy(),
                        "tracklet_b": nxt.loc[ok, "tracklet_id"].to_numpy(),
                        "missing": (nxt.loc[ok, "start"] - t.loc[ok, "end"] - 1).to_numpy(int)})
    assert np.all(out["missing"] >= 1), "consecutive runs must leave a gap"
    out["kind"] = np.where(out["missing"] <= PILOT_GAP_MAX, "fill", "burrow")
    return out


def flag_label(tl: pd.DataFrame) -> pd.Series:
    """First pilot flag of each tracklet's track (cascade order), else ``unflagged``."""
    assert set(FLAGS) <= set(tl.columns), "flag columns missing"
    lab = pd.Series("unflagged", index=tl["tracklet_id"].to_numpy())
    for f in reversed(FLAGS):
        lab[tl[f].astype(bool).to_numpy()] = f
    assert len(lab) == len(tl), "one label per tracklet"
    return lab


# ============================================================
# AGREEMENT
# ============================================================


def agreement(tl: pd.DataFrame, links: pd.DataFrame) -> Dict:
    """Counts of reproduced, contradicted, open and new links (see module docstring)."""
    assert {"tracklet_a", "tracklet_b"} <= set(links.columns), links.columns
    pl = pilot_links(tl)
    gb = links[["tracklet_a", "tracklet_b"]]
    assert gb["tracklet_a"].is_unique and gb["tracklet_b"].is_unique, "links not one-to-one"
    out_of = dict(zip(gb["tracklet_a"], gb["tracklet_b"]))
    into = dict(zip(gb["tracklet_b"], gb["tracklet_a"]))
    res: Dict = {}
    for kind in ("fill", "burrow"):
        k = pl[pl["kind"] == kind]
        same = np.array([out_of.get(a) == b for a, b in zip(k["tracklet_a"], k["tracklet_b"])],
                        dtype=bool)
        other = np.array([(a in out_of or b in into) for a, b in
                          zip(k["tracklet_a"], k["tracklet_b"])], dtype=bool) & ~same
        res[kind] = {"pilot": int(len(k)), "reproduced": int(same.sum()),
                     "contradicted": int(other.sum()), "open": int((~same & ~other).sum())}
    track = dict(zip(tl["tracklet_id"], tl["track"]))
    ends = dict(zip(tl["tracklet_id"], tl["end"]))
    starts = dict(zip(tl["tracklet_id"], tl["start"]))
    cross = np.array([track[a] != track[b] for a, b in zip(gb["tracklet_a"], gb["tracklet_b"])],
                     dtype=bool)
    new = gb[cross]
    miss = np.array([starts[b] - ends[a] - 1 for a, b in zip(new["tracklet_a"], new["tracklet_b"])],
                    dtype=int)
    bins = pd.cut(miss, GAP_BINS).astype(str) if len(new) else pd.Series([], dtype=str)
    lab = flag_label(tl)
    pair = [" + ".join(sorted((lab[a], lab[b]))) for a, b in zip(new["tracklet_a"], new["tracklet_b"])]
    res["new"] = {"links": int(len(new)), "by_gap": pd.Series(bins).value_counts().sort_index().to_dict(),
                  "by_flags": pd.Series(pair, dtype=str).value_counts().to_dict()}
    res["links"] = int(len(gb))
    return res


def load_links(run_dir: Path) -> pd.DataFrame:
    """Linked rows of a ``crab bridge run`` output folder."""
    path = run_dir / "links.parquet"
    assert path.is_file(), f"no links.parquet in {run_dir}"
    t = pq.read_table(path, columns=["tracklet_a", "tracklet_b", "gap_frames", "decision"]).to_pandas()
    linked = t[t["decision"] == "linked"].reset_index(drop=True)
    assert len(linked) > 0 or len(t) == 0, f"no linked rows in {run_dir}"
    return linked


def trajectory_counts(run_dir: Path) -> Dict:
    """Trajectories and their status counts from ``trajectories.parquet``."""
    t = pq.read_table(run_dir / "trajectories.parquet",
                      columns=["n_tracklets", "trajectory_status"]).to_pandas()
    assert len(t) > 0, f"no trajectories in {run_dir}"
    assert t["n_tracklets"].min() >= 1, "empty trajectory"
    return {"trajectories": int(len(t)),
            "status": t["trajectory_status"].value_counts().to_dict()}


# ============================================================
# __main__
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(prog="crab analyze female-agreement", description=__doc__.split("\n\n")[0])

    # ----- required -----
    parser.add_argument("--tracklets", type=Path, required=True,
                        help="tracklets.csv from crab tracklets female-obs")
    parser.add_argument("--run", action="append", nargs=2, metavar=("LABEL", "DIR"), required=True,
                        help="a `crab bridge run` output folder (repeatable)")
    parser.add_argument("--out", type=Path, required=True, help="output JSON")

    args = parser.parse_args()

    # =========================================================
    # COMPARE
    # =========================================================
    tl = pd.read_csv(args.tracklets)
    report: Dict[str, object] = {"tracklets": int(len(tl)), "pilot_tracks": int(tl["track"].nunique())}
    rows: List[Dict] = []
    for label, run_dir in args.run:
        res = agreement(tl, load_links(Path(run_dir)))
        res.update(trajectory_counts(Path(run_dir)))
        report[label] = res
        print(label, json.dumps(res), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")
