#!/usr/bin/env python3

"""
Join female pilot tracks across 11-30 frame gaps, and measure the joins on hidden gaps.

The hand-off pilot (``checks/female_temporal_pilot_v002/source/pilot.py``, frozen)
links detections across at most 10 missed frames, or up to 300 frames at a
labelled burrow. This post-processing step reads a pilot output folder
(``tracks.csv``, ``track_points.csv.gz``) and joins a track's last real
detection to another track's first real detection 11-30 frames later. It
borrows from ``fiddler_crab.bridging`` (male tracklets) only the pieces that
measured well on females (docs/handoff_v008/GAP_BRIDGING_VS_PILOT.md):

- a sqrt gate ``r(dt) = max(r_min, safety * (r0 + k * sqrt(dt)))``, refitted
  on each video to the 99th-percentile net displacement of unbroken runs in
  unflagged female tracks (gap bridging's v002 gate model and constants);
- staged one-to-one assignment (gaps 11-15, then 16-30) with cost
  ``distance / r(dt)``, and a margin veto against near-ties;
- straight-line fill (Hermite fill was worse on females) and a confidence
  label: ``medium`` for 11-15 missing frames, ``low`` for 16-30;
- the planted hold-out: gaps of known length are cut into long, unflagged
  tracks, and decoys whose continuation is deleted test false joins. Plants
  go into the full set of real track endpoints, so every other track is a
  distractor at its true density.

The male skeleton features and the learned S1 scorer are not used: they need
five nodes and were trained on males. Pilot flags are not recomputed; each
chain lists the flags of its tracks so that mixed chains can be reviewed.

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

# ----- numerics -----
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment, nnls
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

# ============================================================
# CONSTANTS
# ============================================================

FPS = 30000 / 1001
PILOT_GAP_MAX = 10                   # pilot.P['gap_max_frames']: shorter gaps are the pilot's
FLICKER_MAX_REAL = 15                # pilot.P['flicker_max_real']
FLAGS = ("flicker", "motionless", "weak", "male_overlap")
FIT_DTS = tuple(range(1, 61))        # gap bridging `fit`: dt = 1..60
FIT_QUANTILE = 0.99
RADIUS_SAFETY, RADIUS_MIN = 1.25, 6.0           # gap_bridging_v007.yaml
UNMATCHED_COST = 0.6                            # gap_bridging_v007.yaml unmatched_cost_sqrt
MARGIN = 0.25                                   # gap_bridging_v007.yaml minimum_cost_margin_sqrt
STAGES = (15, 30)
MEDIUM_MAX = 15                                 # gap_bridging fill_confidence_gaps upper edge
HOLDOUT_GAPS = (11, 15, 20, 25, 30)
MALE_K = 3.73                                   # gap_bridging_v007.yaml radius_k_px (males)

# ============================================================
# GATE
# ============================================================


@dataclass(frozen=True)
class Gate:
    """``r(dt) = max(r_min, safety * (r0 + k * sqrt(dt)))``, or the pilot's linear radius."""
    r0: float
    k: float
    safety: float = RADIUS_SAFETY
    r_min: float = RADIUS_MIN
    linear: bool = False

    def radius(self, dt: np.ndarray) -> np.ndarray:
        """Gate radius in px at ``dt`` frames between endpoints."""
        dt = np.asarray(dt, dtype=float)
        assert np.all(dt >= 1), "dt must be >= 1 frame"
        if self.linear:   # pilot: 12 px + 2 px per missed frame, capped at 30 px
            return np.minimum(12.0 + 2.0 * (dt - 1), 30.0)
        return np.maximum(self.r_min, self.safety * (self.r0 + self.k * np.sqrt(dt)))


def real_runs(frames: np.ndarray) -> List[np.ndarray]:
    """Index arrays of maximal runs of consecutive frames (input sorted, unique)."""
    frames = np.asarray(frames)
    assert frames.ndim == 1, frames.shape
    assert np.all(np.diff(frames) > 0), "frames must be strictly increasing"
    if len(frames) == 0:
        return []
    return np.split(np.arange(len(frames)), np.flatnonzero(np.diff(frames) != 1) + 1)


def displacement_quantiles(real: pd.DataFrame, dts: Sequence[int] = FIT_DTS,
                           q: float = FIT_QUANTILE) -> np.ndarray:
    """``q``-quantile of net displacement over ``dt`` frames inside unbroken real runs.

    Parameters
    ----------
    real : pd.DataFrame
        Real detections ``track, frame, x, y`` of the tracks to fit on.
    dts : Sequence[int]
        Frame offsets.
    q : float
        Quantile in (0, 1).

    Returns
    -------
    np.ndarray
        One quantile per ``dt`` (NaN where no run is long enough).
    """
    assert 0 < q < 1 and min(dts) >= 1, (q, min(dts))
    pools: Dict[int, List[np.ndarray]] = {dt: [] for dt in dts}
    for _, g in real.sort_values(["track", "frame"]).groupby("track", sort=False):
        xy = g[["x", "y"]].to_numpy(float)
        for r in real_runs(g["frame"].to_numpy()):
            for dt in dts:
                if len(r) > dt:
                    pools[dt].append(np.linalg.norm(xy[r][dt:] - xy[r][:-dt], axis=1))
    out = np.array([np.quantile(np.concatenate(pools[d]), q) if pools[d] else np.nan for d in dts])
    assert out.shape == (len(dts),), out.shape
    return out


def fit_gate(dts: Sequence[int], disp: np.ndarray) -> Gate:
    """Non-negative least squares of ``disp ~ r0 + k sqrt(dt)`` (gap bridging's fit)."""
    dts, disp = np.asarray(dts, float), np.asarray(disp, float)
    ok = np.isfinite(disp)
    assert ok.sum() >= 2, "need at least two finite displacement quantiles"
    (r0, k), _ = nnls(np.c_[np.ones(ok.sum()), np.sqrt(dts[ok])], disp[ok])
    gate = Gate(r0=float(r0), k=float(k))
    assert gate.r0 >= 0 and gate.k >= 0, gate
    return gate

# ============================================================
# ENDPOINTS AND CANDIDATES
# ============================================================


def endpoints(real: pd.DataFrame) -> pd.DataFrame:
    """First and last real detection of each track: ``track, f0, x0, y0, f1, x1, y1, n_real``."""
    assert {"track", "frame", "x", "y"} <= set(real.columns), real.columns
    r = real.sort_values(["track", "frame"])
    g = r.groupby("track")
    e = pd.DataFrame({"f0": g["frame"].first(), "x0": g["x"].first(), "y0": g["y"].first(),
                      "f1": g["frame"].last(), "x1": g["x"].last(), "y1": g["y"].last(),
                      "n_real": g.size()}).reset_index()
    assert (e["f1"] >= e["f0"]).all(), "a track ends before it starts"
    return e


def candidate_pairs(ends: pd.DataFrame, gate: Gate, min_gap: int, max_gap: int) -> pd.DataFrame:
    """Every END -> START pair with ``min_gap <= missing <= max_gap`` inside the gate.

    Parameters
    ----------
    ends : pd.DataFrame
        Output of :func:`endpoints`.
    gate : Gate
        Gate model.
    min_gap, max_gap : int
        Missing-frame range (``missing = f0_b - f1_a - 1``).

    Returns
    -------
    pd.DataFrame
        ``a, b, missing, dist, radius, cost`` with ``cost = dist / radius <= 1``.
    """
    assert 1 <= min_gap <= max_gap, (min_gap, max_gap)
    s = ends.sort_values("f0")
    sf, sxy, sid = s["f0"].to_numpy(), s[["x0", "y0"]].to_numpy(float), s["track"].to_numpy()
    rows = []
    for a, f1, x1, y1 in ends[["track", "f1", "x1", "y1"]].itertuples(index=False):
        lo, hi = np.searchsorted(sf, f1 + 1 + min_gap), np.searchsorted(sf, f1 + 1 + max_gap, "right")
        if hi <= lo:
            continue
        dt = sf[lo:hi] - f1
        d = np.hypot(sxy[lo:hi, 0] - x1, sxy[lo:hi, 1] - y1)
        rad = gate.radius(dt)
        k = d <= rad
        rows.extend(zip([a] * int(k.sum()), sid[lo:hi][k], dt[k] - 1, d[k], rad[k]))
    c = pd.DataFrame(rows, columns=["a", "b", "missing", "dist", "radius"])
    c["cost"] = c["dist"] / c["radius"]
    assert (c["cost"] <= 1 + 1e-12).all() and (c["a"] != c["b"]).all(), "gate or self-pair violated"
    return c.reset_index(drop=True)

# ============================================================
# ASSIGNMENT
# ============================================================


def _component_assign(c: pd.DataFrame) -> List[int]:
    """Row indices of ``c`` chosen by a one-to-one assignment with unmatched cost."""
    ua, ub = np.unique(c["a"]), np.unique(c["b"])
    na, nb = len(ua), len(ub)
    big = 1e6
    m = np.full((na + nb, nb + na), big)
    ia, ib = np.searchsorted(ua, c["a"]), np.searchsorted(ub, c["b"])
    m[ia, ib] = c["cost"].to_numpy()
    m[np.arange(na), nb + np.arange(na)] = UNMATCHED_COST          # a left unmatched
    m[na + np.arange(nb), np.arange(nb)] = UNMATCHED_COST          # b left unmatched
    m[na:, nb:] = 0.0
    r, k = linear_sum_assignment(m)
    pick = {(i, j) for i, j in zip(r, k) if i < na and j < nb and m[i, j] < big}
    chosen = [int(x) for x, i, j in zip(c.index, ia, ib) if (i, j) in pick]
    assert len(chosen) == len(pick), "duplicate candidate rows"
    return chosen


def assign(c: pd.DataFrame) -> pd.DataFrame:
    """One-to-one links over candidates ``c``, each connected component solved exactly.

    Leaving an endpoint unmatched costs ``UNMATCHED_COST``; pairs cost
    ``distance / r(dt)``. The margin veto is applied by :func:`link`.
    """
    assert {"a", "b", "cost"} <= set(c.columns), c.columns
    if c.empty:
        return c.copy()
    ids = pd.Index(np.unique(np.r_[c["a"].to_numpy(), c["b"].to_numpy()]))
    n = len(ids)
    ia, ib = ids.get_indexer(c["a"]), ids.get_indexer(c["b"])
    graph = coo_matrix((np.ones(len(c)), (ia, ib)), shape=(n, n))
    _, lab = connected_components(graph, directed=False)
    chosen: List[int] = []
    for _, part in c.groupby(lab[ia]):
        chosen.extend(_component_assign(part))
    out = c.loc[sorted(chosen)].copy()
    assert out["a"].is_unique and out["b"].is_unique, "assignment is not one-to-one"
    return out


def link(ends: pd.DataFrame, gate: Gate, margin: float = MARGIN, min_gap: int = PILOT_GAP_MAX + 1,
         stages: Sequence[int] = STAGES) -> pd.DataFrame:
    """Staged linking: gaps up to each stage bound, removing linked endpoints after each stage.

    Alternatives for the margin veto are all remaining candidates up to the
    last stage, so a short join is refused when a longer one is about as good.

    Parameters
    ----------
    ends : pd.DataFrame
        Output of :func:`endpoints` (the tracks allowed to link).
    gate : Gate
        Gate model.
    margin : float
        Margin veto (normalized cost).
    min_gap : int
        Smallest missing-frame count considered.
    stages : Sequence[int]
        Increasing upper bounds of missing frames.

    Returns
    -------
    pd.DataFrame
        ``a, b, missing, dist, radius, cost, alt_cost, status, stage, confidence``.
    """
    assert list(stages) == sorted(stages) and stages[0] >= min_gap, (stages, min_gap)
    cand = candidate_pairs(ends, gate, min_gap, stages[-1])
    used_a, used_b, parts = set(), set(), []
    for stage in stages:
        free = cand[~cand["a"].isin(used_a) & ~cand["b"].isin(used_b)]
        chosen = assign(free[free["missing"] <= stage]).assign(alt_cost=np.inf, status="linked")
        for i, r in chosen.iterrows():   # veto against every remaining alternative
            alt = free.loc[((free["a"] == r.a) ^ (free["b"] == r.b)), "cost"].min()
            chosen.at[i, "alt_cost"] = alt if np.isfinite(alt) else np.inf
            if margin > 0 and alt - r.cost < margin:
                chosen.at[i, "status"] = "vetoed"
        ok = chosen[chosen["status"] == "linked"]
        used_a |= set(ok["a"])
        used_b |= set(ok["b"])
        parts.append(chosen.assign(stage=stage))
    out = pd.concat(parts, ignore_index=True) if parts else cand.iloc[:0]
    out["confidence"] = np.where(out["missing"] <= MEDIUM_MAX, "medium", "low")
    ok = out[out["status"] == "linked"]
    assert ok["a"].is_unique and ok["b"].is_unique, "a track joined twice"
    return out.reset_index(drop=True)

# ============================================================
# CHAINS AND FILL
# ============================================================


def chains(tracks: Sequence[int], links: pd.DataFrame) -> pd.DataFrame:
    """``track, chain, position``: each chain is named after its first track."""
    nxt = dict(zip(links["a"], links["b"]))
    has_prev = set(links["b"])
    rows = []
    for head in sorted(set(tracks) - has_prev):
        t, pos = head, 0
        for _ in range(len(nxt) + 1):   # bounded walk along the chain
            rows.append((t, head, pos))
            if t not in nxt:
                break
            t, pos = nxt[t], pos + 1
    out = pd.DataFrame(rows, columns=["track", "chain", "position"])
    assert out["track"].is_unique and set(out["track"]) == set(tracks), "chains must partition the tracks"
    return out


def fill_points(links: pd.DataFrame, ends: pd.DataFrame) -> pd.DataFrame:
    """Straight-line positions for every missing frame of every link (``kind = link_interp``)."""
    e = ends.set_index("track")
    rows = []
    for a, b in links[["a", "b"]].itertuples(index=False):
        f1, x1, y1 = e.at[a, "f1"], e.at[a, "x1"], e.at[a, "y1"]
        f0, x0, y0 = e.at[b, "f0"], e.at[b, "x0"], e.at[b, "y0"]
        assert f0 > f1 + 1, (a, b, f1, f0)
        t = (np.arange(f1 + 1, f0) - f1) / (f0 - f1)
        rows.append(pd.DataFrame({"a": a, "b": b, "frame": np.arange(f1 + 1, f0),
                                  "x": x1 + t * (x0 - x1), "y": y1 + t * (y0 - y1)}))
    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["a", "b", "frame", "x", "y"])
    out["kind"] = "link_interp"
    assert out[["x", "y"]].notna().all().all(), "NaN fill"
    return out

# ============================================================
# HOLD-OUT
# ============================================================


def _cut_frames(frames: np.ndarray, gap: int, min_side: int) -> np.ndarray:
    """Real frames ``c`` where ``c + gap + 1`` is real and both sides keep ``min_side`` real frames."""
    fs = set(frames.tolist())
    i = np.arange(len(frames))
    ok = np.array([f + gap + 1 in fs for f in frames]) & (i + 1 >= min_side)
    right = len(frames) - np.searchsorted(frames, frames + gap + 1)
    ok &= right >= min_side
    assert ok.shape == frames.shape, ok.shape
    return frames[ok]


def plant(real: pd.DataFrame, donors: Sequence[int], gaps: Sequence[int], per_gap: int, decoys_per_gap: int,
          rng: np.random.Generator, hard: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Cut known gaps into donor tracks; delete the continuation of decoys.

    A plain plant cuts at the donor's middle admissible frame. A ``hard`` plant
    cuts where the crab moved farthest across the hidden frames, which is
    closer to real losses than a cut through a crab sitting still.

    Parameters
    ----------
    real : pd.DataFrame
        Real detections ``track, frame, x, y`` of every track.
    donors : Sequence[int]
        Tracks that may be cut (long, unflagged).
    gaps : Sequence[int]
        Missing-frame counts to plant.
    per_gap, decoys_per_gap : int
        Plants and decoys per gap length (fewer if donors run out).
    rng : np.random.Generator
        Sampling generator.
    hard : bool
        Cut at the largest displacement across the gap.

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        The modified real detections, and one row per plant:
        ``kind (plant/decoy), gap, donor, left, right, jump_px`` (``right`` -1 for decoys).
    """
    assert per_gap >= 0 and decoys_per_gap >= 0 and min(gaps) >= 1, (per_gap, decoys_per_gap, gaps)
    by = {t: g.sort_values("frame") for t, g in real[real["track"].isin(donors)].groupby("track")}
    pool = list(rng.permutation(sorted(by)))
    next_id = int(real["track"].max()) + 1
    keep, new, recs = real[~real["track"].isin(donors)], [], []
    for gap in gaps:
        for kind, n in (("plant", per_gap), ("decoy", decoys_per_gap)):
            for _ in range(n):
                hit = _next_donor(pool, by, gap, hard)
                if hit is None:
                    break
                t, c, jump = hit
                g = by.pop(t)
                left = g[g["frame"] <= c].assign(track=next_id)
                right = g[g["frame"] > c + gap].assign(track=next_id + 1)
                new += [left, right] if kind == "plant" else [left]
                recs.append((kind, gap, t, next_id, next_id + 1 if kind == "plant" else -1, jump))
                next_id += 2
    rest = [g for g in by.values()]
    out = pd.concat([keep] + rest + new, ignore_index=True)
    plants = pd.DataFrame(recs, columns=["kind", "gap", "donor", "left", "right", "jump_px"])
    assert out.groupby("track")["frame"].apply(lambda s: s.is_unique).all(), "duplicate frames in a track"
    return out, plants


def _next_donor(pool: List[int], by: Dict[int, pd.DataFrame], gap: int,
                hard: bool) -> Optional[Tuple[int, int, float]]:
    """Pop donors until one admits a cut of ``gap``; return ``(track, cut frame, jump px)`` or None."""
    assert gap >= 1, gap
    for _ in range(len(pool)):
        t = pool.pop()
        cuts = _cut_frames(by[t]["frame"].to_numpy(), gap, FLICKER_MAX_REAL + 1)
        if len(cuts):
            pos = by[t].set_index("frame")[["x", "y"]]
            d = pos.loc[cuts + gap + 1].to_numpy() - pos.loc[cuts].to_numpy()
            jump = np.hypot(d[:, 0], d[:, 1])
            i = int(np.argmax(jump)) if hard else len(cuts) // 2
            return int(t), int(cuts[i]), float(jump[i])
        pool.insert(0, t)   # keep it for a shorter gap
    return None


def score(links: pd.DataFrame, plants: pd.DataFrame) -> pd.DataFrame:
    """Per gap: plants, correct, wrong, missed, precision, recall, decoys, decoys_joined."""
    ok = links[links["status"] == "linked"]
    nxt, prev = dict(zip(ok["a"], ok["b"])), dict(zip(ok["b"], ok["a"]))
    rows = []
    for gap, g in plants.groupby("gap"):
        p, d = g[g["kind"] == "plant"], g[g["kind"] == "decoy"]
        correct = sum(nxt.get(a) == b for a, b in zip(p["left"], p["right"]))
        wrong = {(a, nxt[a]) for a, b in zip(p["left"], p["right"]) if a in nxt and nxt[a] != b}
        wrong |= {(prev[b], b) for a, b in zip(p["left"], p["right"]) if b in prev and prev[b] != a}
        joined = sum(a in nxt for a in d["left"])
        found = correct + len(wrong)
        rows.append(dict(gap=int(gap), plants=len(p), correct=int(correct), wrong=len(wrong),
                         missed=int(len(p) - correct), precision=correct / found if found else np.nan,
                         recall=correct / len(p) if len(p) else np.nan, decoys=len(d), decoys_joined=int(joined)))
    out = pd.DataFrame(rows)
    assert (out["correct"] <= out["plants"]).all(), "more correct than planted"
    return out


def holdout(real: pd.DataFrame, eligible: Sequence[int], donors: Sequence[int], gates: Dict[str, Gate],
            margins: Sequence[float], seeds: Sequence[int], per_gap: int, decoys: int) -> pd.DataFrame:
    """Planted hold-out for every plant mode x gate x margin x seed (same plants within a seed and mode).

    Parameters
    ----------
    real : pd.DataFrame
        Real detections of every track.
    eligible : Sequence[int]
        Tracks allowed to link (pieces of cut donors are always allowed).
    donors : Sequence[int]
        Tracks that may be cut.
    gates : Dict[str, Gate]
        Named gate models.
    margins : Sequence[float]
        Margin-veto values.
    seeds : Sequence[int]
        Plant seeds.
    per_gap, decoys : int
        Plants and decoys per gap length and seed.

    Returns
    -------
    pd.DataFrame
        :func:`score` rows with ``mode, gate, margin, seed`` and median ``jump_px`` columns.
    """
    assert set(donors) <= set(eligible), "donors must be eligible"
    assert gates and margins and seeds, "empty sweep"
    out = []
    for mode, seed in [(m, s) for m in ("middle", "hard") for s in seeds]:
        mod, plants = plant(real, donors, HOLDOUT_GAPS, per_gap, decoys, np.random.default_rng(seed), mode == "hard")
        allowed = set(eligible) - set(plants["donor"]) | set(plants["left"]) | set(plants["right"])
        ends = endpoints(mod[mod["track"].isin(allowed)])
        jump = plants[plants["kind"] == "plant"].groupby("gap")["jump_px"].median()
        for (name, gate) in gates.items():
            for m in margins:
                s = score(link(ends, gate, m), plants)
                out.append(s.assign(mode=mode, gate=name, margin=m, seed=seed, jump_px=s["gap"].map(jump)))
    return pd.concat(out, ignore_index=True)


def pooled(h: pd.DataFrame) -> pd.DataFrame:
    """Hold-out rows pooled over seeds, per mode, gate, margin and gap (plus an ``all`` row)."""
    keys = [k for k in ("mode", "gate", "margin") if k in h.columns]
    assert {"gate", "margin", "gap"} <= set(h.columns), h.columns
    s = ["plants", "correct", "wrong", "missed", "decoys", "decoys_joined"]
    a = h.groupby(keys + ["gap"])[s].sum().reset_index()
    b = h.groupby(keys)[s].sum().reset_index().assign(gap="all")
    p = pd.concat([a, b], ignore_index=True)
    p["precision"] = p["correct"] / (p["correct"] + p["wrong"])
    p["recall"] = p["correct"] / p["plants"]
    p["decoy_join_rate"] = p["decoys_joined"] / p["decoys"]
    assert (p["recall"].dropna() <= 1).all(), "recall above 1"
    return p

# ============================================================
# WHOLE-VIDEO SUMMARY
# ============================================================


def summarize(tracks: pd.DataFrame, real: pd.DataFrame, links: pd.DataFrame, ch: pd.DataFrame) -> Dict:
    """Join counts, continuity before and after, and chains that mix pilot flags."""
    ok = links[links["status"] == "linked"]
    t = tracks.set_index("track")
    span = real.groupby("track")["frame"].agg(["min", "max"])
    c = ch.join(span, on="track").groupby("chain").agg(f0=("min", "min"), f1=("max", "max"), n=("track", "size"))
    dur_track = (span["max"] - span["min"] + 1) / FPS
    dur_chain = ((c["f1"] - c["f0"] + 1) / FPS).reindex(ch["chain"]).set_axis(ch["track"])
    n_real = real.groupby("track").size()
    flag = t[list(FLAGS[1:])].astype(bool)
    label = flag.idxmax(axis=1).where(flag.any(axis=1), "unflagged")
    lab = ch.assign(label=label.reindex(ch["track"]).values).groupby("chain")["label"]
    mixed = lab.nunique()
    mix_kinds = lab.agg(lambda s: "+".join(sorted(set(s))))[mixed > 1].value_counts().to_dict()

    def share(d: pd.Series, s: float) -> float:
        return float(n_real[d.reindex(n_real.index) >= s].sum() / n_real.sum())

    out = {"links": int(len(ok)), "links_by_confidence": ok["confidence"].value_counts().to_dict(),
           "vetoed": int((links["status"] == "vetoed").sum()), "chains_multi_track": int((c["n"] > 1).sum()),
           "longest_chain_tracks": int(c["n"].max()),
           "share_real_in_ge10s": {"tracks": share(dur_track, 10), "chains": share(dur_chain, 10)},
           "chains_mixing_flags": int((mixed > 1).sum()), "chains_mixing_flags_by_kind": mix_kinds,
           "fill_points": int((ok["missing"]).sum())}
    assert out["links"] <= len(tracks), out
    return out

# ============================================================
# I/O
# ============================================================


def load_pilot(folder: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """``tracks.csv`` and the real rows of ``track_points.csv.gz``."""
    assert (folder / "tracks.csv").is_file(), f"no tracks.csv in {folder}"
    tracks = pd.read_csv(folder / "tracks.csv")
    pts = pd.read_csv(folder / "track_points.csv.gz", usecols=["track", "frame", "x", "y", "kind"])
    real = pts[pts["kind"] == "real"].drop(columns="kind").reset_index(drop=True)
    assert set(real["track"]) <= set(tracks["track"]), "points for unknown tracks"
    return tracks, real


def groups(tracks: pd.DataFrame, include_flicker: bool) -> Tuple[List[int], List[int]]:
    """Tracks allowed to link, and unflagged donor tracks for the hold-out."""
    f = tracks[list(FLAGS)].astype(bool)
    eligible = tracks.loc[include_flicker | ~f["flicker"], "track"].tolist()
    donors = tracks.loc[~f.any(axis=1), "track"].tolist()
    assert set(donors) <= set(eligible), "donor not eligible"
    return eligible, donors


def run(pilot: Path, out: Path, seeds: Sequence[int], per_gap: int, decoys: int, margin: float,
        include_flicker: bool, log: Callable[[str], None]) -> Dict:
    """Fit the gate, run the hold-out sweep, link the whole video, and write every table."""
    tracks, real = load_pilot(pilot)
    eligible, donors = groups(tracks, include_flicker)
    disp = displacement_quantiles(real[real["track"].isin(donors)])
    gate = fit_gate(FIT_DTS, disp)
    log(f"gate r0={gate.r0:.2f} k={gate.k:.2f}; eligible {len(eligible)} donors {len(donors)}")
    gates = {"female_fit": gate, "male_v002": Gate(0.0, MALE_K), "pilot_linear": Gate(0, 0, linear=True)}
    h = holdout(real, eligible, donors, gates, sorted({0.0, margin}), seeds, per_gap, decoys)
    h.to_csv(out / "holdout.csv", index=False)
    pooled(h).round(4).to_csv(out / "holdout_pooled.csv", index=False)
    ends = endpoints(real[real["track"].isin(eligible)])
    links = link(ends, gate, margin)
    ok = links[links["status"] == "linked"]
    ch = chains(tracks["track"].tolist(), ok)
    links.to_csv(out / "links.csv", index=False)
    ch.to_csv(out / "chains.csv", index=False)
    fill_points(ok, ends).to_csv(out / "link_points.csv.gz", index=False)
    summary = {"pilot": str(pilot), "gate": asdict(gate),
               "displacement_q99_px": dict(zip(map(str, FIT_DTS), np.round(disp, 3).tolist())),
               "params": {"min_gap": PILOT_GAP_MAX + 1, "stages": list(STAGES), "margin": margin,
                          "unmatched_cost": UNMATCHED_COST, "include_flicker": include_flicker,
                          "seeds": list(seeds), "per_gap": per_gap, "decoys_per_gap": decoys,
                          "holdout_gaps": list(HOLDOUT_GAPS)},
               "whole_video": summarize(tracks, real, links, ch)}
    (out / "SUMMARY.json").write_text(json.dumps(summary, indent=1))
    return summary

# ============================================================
# __main__
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(prog="crab bridge female-link", description=__doc__.split("\n\n")[0])

    # ----- required -----
    parser.add_argument("--pilot", type=Path, required=True, help="pilot folder: tracks.csv, track_points.csv.gz")
    parser.add_argument("--out", type=Path, required=True)

    # ----- optional -----
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--per-gap", type=int, default=40, help="plants per gap length and seed")
    parser.add_argument("--decoys", type=int, default=20, help="decoys per gap length and seed")
    parser.add_argument("--margin", type=float, default=MARGIN)
    parser.add_argument("--include-flicker", action="store_true")

    args = parser.parse_args()
    assert not (args.out / "SUMMARY.json").exists(), f"{args.out} already has SUMMARY.json; refusing to overwrite"
    args.out.mkdir(parents=True, exist_ok=True)

    # =========================================================
    # RUN
    # =========================================================
    result = run(args.pilot, args.out, args.seeds, args.per_gap, args.decoys, args.margin,
                 args.include_flicker, lambda s: print(s, flush=True))
    print(json.dumps(result["whole_video"], indent=1), flush=True)
    print("Done.", flush=True)
