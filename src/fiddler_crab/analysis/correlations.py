#!/usr/bin/env python3

"""
Spatial and temporal correlation functions of males and females (`crab analyze correlations`).

Reads, per camera of a ``crab run`` output, the gap-bridged trajectory points of
each sex (``<camera>/<sex>_bridge/observations.parquet``: observed, recovered
and interpolated points of every non-spurious trajectory) on the run's frame
window, and writes one tidy table of correlation curves with uncertainty bands:

- spatial, from frames sampled every ``spatial_stride`` frames: the pair
  correlation g(r) with the translation (edge) correction for the image
  rectangle; the same-time / time-mixed pair-density ratio R(r), whose baseline
  pairs positions ``mixed_offsets`` frames apart, leaving out a trajectory paired
  with itself (D-031; a crab whose trajectory broke can still meet itself under
  another id); and nearest-neighbour CDFs;
- male-female cross terms: g_MF(r), R_MF(r), and the CDF of the distance from
  each crab to the nearest crab of the other sex. Below ~25 px these mix in one
  animal detected by both sex models;
- density: autocorrelations of the count per frame (raw and linearly detrended)
  and of coarse-cell counts (each cell's mean removed, and also the total-count
  profile), and the male-female cross-correlations of the counts and of the
  cell counts;
- motion, on unbroken stretches of each trajectory: mean squared displacement,
  the 2-D non-Gaussian parameter alpha2, the connected velocity autocorrelation
  of ``vacf_window``-frame velocities, and the self van Hove radial density;
- female/male ratios of g(r), R(r) and the MSD.

Bands: the window is cut into ``n_blocks`` equal blocks of frames; spatial
pairs are assigned to the block of their (first) frame and displacements to the
block of their origin. Every bootstrap draw resamples blocks with replacement,
with the same draw for both sexes, so ratio bands are paired. The density
functions cannot be block-resampled at long lags in a short window: the count
ACF carries Bartlett's large-sample band; the count cross-correlation the band
of the independence null (Bartlett, widened by both series' memory); and the
cell-pooled ACFs and cross-correlation a bootstrap over cells, which ignores
memory in time (on independent synthetic sexes its 95% band covered zero
85-95% of the time). Bands are approximate: blocks a few seconds long are not
independent for slow quantities.

The estimators port ``analyses/male_particle_eda_v001/analysis.py`` (pinned)
with three corrections: the ACF normalizes every lag by the series length
(DEFECTS.md D-028), blocks are of equal length (D-029), and the time-mixed
baseline leaves out self-pairs (D-031). The time-mixed baseline is not circular. tests/analysis/test_correlations.py checks the port
against the pinned functions.

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import argparse
import json
import warnings
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

# ----- numerics -----
import numpy as np
import pandas as pd
from scipy.signal import detrend
from scipy.special import erfinv
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

# ----- local modules -----
from fiddler_crab.io.receipts import atomic_json, sha256

# ============================================================
# CONSTANTS
# ============================================================

DT = 1001 / 30000                      # frame interval of the cameras, s
SEXES = ("male", "female")
Stats = Dict[str, np.ndarray]          # per-block sums; first axis is the block (or the draw)
Estimator = Callable[[Stats], np.ndarray]


@dataclass(frozen=True)
class CorrelationConfig:
    """Sampling, binning and bootstrap settings (frames unless stated)."""

    spatial_stride: int = 10
    pair_edges: Tuple[float, ...] = tuple(float(v) for v in np.arange(0, 2025, 25.0))
    nn_edges: Tuple[float, ...] = tuple(float(v) for v in np.arange(0, 1005, 5.0))
    mixed_offsets: Tuple[int, ...] = (300, 600, 900)
    cells: Tuple[int, int] = (24, 14)
    acf_maxlag: int = 60                # in samples of ``spatial_stride`` frames
    motion_lags: Tuple[int, ...] = (1, 3, 10, 30, 60, 150, 300, 600)
    motion_stride: int = 10
    vacf_window: int = 10
    vacf_lags: Tuple[int, ...] = (0, 10, 30, 60, 150, 300)
    vanhove_lags: Tuple[int, ...] = (3, 30, 300)
    radial_edges: Tuple[float, ...] = tuple(float(v) for v in np.r_[0.0, np.geomspace(0.1, 20000, 100)])
    windows: Tuple[Tuple[float, float], ...] = ((25.0, 50.0), (50.0, 100.0), (100.0, 200.0), (1000.0, 2000.0))
    n_blocks: int = 10
    draws: int = 1000
    level: float = 0.95
    seed: int = 20261228


@dataclass(frozen=True)
class Points:
    """Trajectory points of one sex on one camera, sorted by (track, frame)."""

    track: np.ndarray
    frame: np.ndarray
    xy: np.ndarray

    def __post_init__(self) -> None:
        assert len(self.track) == len(self.frame) == len(self.xy), "ragged points"
        assert self.xy.ndim == 2 and self.xy.shape[1] == 2, self.xy.shape


@dataclass(frozen=True)
class Spec:
    """One curve: its quantity, group (sex, cross or ratio), x values and estimator."""

    quantity: str
    group: str
    x: np.ndarray
    estimator: Estimator

# ============================================================
# LOADING
# ============================================================


def points_from_table(table: pd.DataFrame) -> Points:
    """Points from a table with ``track``, ``frame``, ``x``, ``y``; tracks become 0..n-1."""
    assert {"track", "frame", "x", "y"} <= set(table.columns), list(table.columns)
    t = table.sort_values(["track", "frame"], kind="stable")
    codes, _ = pd.factorize(t["track"], sort=True)
    xy = t[["x", "y"]].to_numpy(float)
    assert np.isfinite(xy).all(), "non-finite positions"
    assert not t.duplicated(["track", "frame"]).any(), "a track has two points in one frame"
    return Points(codes.astype(np.int64), t["frame"].to_numpy(np.int64), xy)


def load_bridge_points(path: Path) -> Tuple[Points, Dict[str, float]]:
    """Points of every non-spurious trajectory in a bridging ``observations.parquet``, and counts."""
    assert path.is_file(), f"no bridging output {path}"
    cols = ["frame", "trajectory_id", "trajectory_status", "source", "body_x", "body_y"]
    obs = pd.read_parquet(path, columns=cols)
    keep = obs.loc[obs.trajectory_id.notna() & obs.trajectory_status.ne("spurious")]
    table = keep.rename(columns={"trajectory_id": "track", "body_x": "x", "body_y": "y"})
    points = points_from_table(table)
    counts = {"points": float(len(keep)), "tracks": float(keep.trajectory_id.nunique()),
              "interpolated_share": float(keep.source.ne("observed").mean()) if len(keep) else 0.0}
    assert counts["points"] == len(points.frame)
    return points, counts

# ============================================================
# PAIR AND DISPLACEMENT ESTIMATORS
# ============================================================


def segments(ids: np.ndarray, frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Segment index of every row and segment lengths: runs of one id in consecutive frames."""
    assert len(ids) == len(frame) and len(ids) > 0, (len(ids), len(frame))
    starts = np.r_[True, (ids[1:] != ids[:-1]) | (np.diff(frame) != 1)]
    seg = np.cumsum(starts) - 1
    lengths = np.bincount(seg)
    assert lengths.sum() == len(ids)
    return seg, lengths


def lag_pairs(seg: np.ndarray, frame: np.ndarray, lag: int, stride: int) -> np.ndarray:
    """Rows ``i`` with ``frame % stride == 0`` whose segment still holds row ``i + lag``."""
    assert lag >= 0 and stride >= 1, (lag, stride)
    i = np.flatnonzero(frame % stride == 0)
    i = i[i + lag < len(seg)]
    out = i[seg[i] == seg[i + lag]]
    assert np.all(out + lag < len(seg))
    return out


def displacement_moments(delta: np.ndarray) -> Tuple[float, float]:
    """MSD and the 2-D non-Gaussian parameter <r^4>/(2<r^2>^2) - 1 (NaN when MSD is 0)."""
    delta = np.asarray(delta, float)
    assert delta.ndim == 2 and delta.shape[1] == 2 and len(delta), delta.shape
    assert np.isfinite(delta).all(), "non-finite displacement"
    r2 = np.sum(delta**2, axis=1)
    msd = float(r2.mean())
    # Scale before squaring: msd**2 underflows to 0 for subnormal steps (D-032).
    alpha2 = float(np.mean((r2 / msd) ** 2) / 2 - 1) if msd > 0 else float("nan")
    return msd, alpha2


def translation_weights(dxy: np.ndarray, width: float, height: float) -> np.ndarray:
    """Edge correction |W| / |W cap (W + h)| of separations ``dxy`` in a width x height frame."""
    adx, ady = np.abs(dxy[:, 0]), np.abs(dxy[:, 1])
    assert np.all(adx < width) and np.all(ady < height), "separation larger than the frame"
    w = width * height / ((width - adx) * (height - ady))
    assert np.all(w >= 1)
    return w


def pair_histograms(a: np.ndarray, edges: np.ndarray, width: float, height: float,
                    b: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Pair counts and translation-weighted counts per distance bin.

    Parameters
    ----------
    a, b : (n, 2) positions. Without ``b``, the unordered pairs within ``a``;
        with it, all ordered pairs (a_i, b_j).
    edges : bin edges, px.
    width, height : frame size, px.

    Returns
    -------
    (counts, weighted), each of length ``len(edges) - 1``.
    """
    nbins = len(edges) - 1
    if b is None:
        if len(a) < 2:
            return np.zeros(nbins), np.zeros(nbins)
        ii, jj = np.triu_indices(len(a), 1)
        dxy = a[ii] - a[jj]
    else:
        if len(a) == 0 or len(b) == 0:
            return np.zeros(nbins), np.zeros(nbins)
        dxy = (a[:, None, :] - b[None, :, :]).reshape(-1, 2)
    r = np.hypot(dxy[:, 0], dxy[:, 1])
    counts = np.histogram(r, edges)[0].astype(float)
    weighted = np.histogram(r, edges, weights=translation_weights(dxy, width, height))[0]
    assert np.all(weighted >= counts - 1e-9)
    return counts, weighted


def nearest_distances(a: np.ndarray, b: Optional[np.ndarray] = None) -> np.ndarray:
    """Distance from each point of ``a`` to the nearest other point of ``a`` (or of ``b``)."""
    if b is None:
        if len(a) < 2:
            return np.empty(0)
        out = cKDTree(a).query(a, k=2)[0][:, 1]
    else:
        if len(a) == 0 or len(b) == 0:
            return np.empty(0)
        out = cKDTree(b).query(a, k=1)[0]
    assert len(out) == len(a) and np.all(out >= 0)
    return np.asarray(out, float)

# ============================================================
# TIME-SERIES ESTIMATORS
# ============================================================


def acf(x: np.ndarray, maxlag: int) -> np.ndarray:
    """Autocorrelation summed over columns, every lag divided by T (bounded by one, D-028)."""
    x = np.asarray(x, float)
    x = x[:, None] if x.ndim == 1 else x
    assert 0 <= maxlag < len(x), (maxlag, len(x))
    x = x - x.mean(axis=0)
    var = float(np.sum(x * x))
    if var == 0:
        return np.full(maxlag + 1, np.nan)
    out = np.array([np.sum(x[: len(x) - k] * x[k:]) / var for k in range(maxlag + 1)])
    assert np.isclose(out[0], 1.0)
    return out


def cross_correlation(x: np.ndarray, y: np.ndarray, maxlag: int) -> Tuple[np.ndarray, np.ndarray]:
    """sum_t x(t) . y(t + k) / sqrt(sum x^2 sum y^2) for k = -maxlag..maxlag (columns centred)."""
    x = np.asarray(x, float).reshape(len(x), -1)
    y = np.asarray(y, float).reshape(len(y), -1)
    assert x.shape == y.shape and 0 <= maxlag < len(x), (x.shape, y.shape, maxlag)
    x, y = x - x.mean(axis=0), y - y.mean(axis=0)
    norm = float(np.sqrt(np.sum(x * x) * np.sum(y * y)))
    lags = np.arange(-maxlag, maxlag + 1)
    if norm == 0:
        return lags, np.full(len(lags), np.nan)
    n = len(x)
    out = np.array([np.sum(x[: n - k] * y[k:]) if k >= 0 else np.sum(x[-k:] * y[: n + k])
                    for k in lags]) / norm
    assert np.all(np.abs(out) <= 1 + 1e-9)
    return lags, out


def lag_sums(x: np.ndarray, y: np.ndarray, lags: np.ndarray) -> np.ndarray:
    """Per column c and lag k: sum_t x_c(t) y_c(t + k), shape (columns, lags); inputs (T, columns)."""
    assert x.shape == y.shape and x.ndim == 2, (x.shape, y.shape)
    n = len(x)
    assert np.all(np.abs(lags) < n), "lag longer than the series"
    out = np.empty((x.shape[1], len(lags)))
    for i, k in enumerate(lags):
        out[:, i] = (x[: n - k] * y[k:]).sum(axis=0) if k >= 0 else (x[-k:] * y[: n + k]).sum(axis=0)
    return out


def cell_bootstrap(num: np.ndarray, den_x: np.ndarray, den_y: np.ndarray, rng: np.random.Generator,
                   draws: int, level: float) -> Tuple[np.ndarray, np.ndarray]:
    """Percentile band of sum_c num_c / sqrt(sum_c den_x_c sum_c den_y_c), resampling cells.

    Cells are drawn with replacement; one shared draw per call, so every lag uses the same cells.
    """
    assert num.shape[0] == len(den_x) == len(den_y) and 0 < level < 1, (num.shape, len(den_x))
    counts = resample_counts(rng, len(den_x), draws)
    with np.errstate(invalid="ignore", divide="ignore"):
        est = (counts @ num) / np.sqrt((counts @ den_x) * (counts @ den_y))[:, None]
    q = (1 - level) / 2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        lo, hi = np.nanquantile(est, [q, 1 - q], axis=0)
    assert lo.shape == hi.shape == (num.shape[1],)
    return lo, hi


def bartlett_halfwidth(rho: np.ndarray, n: int, z: float) -> np.ndarray:
    """Half-width z * sqrt((1 + 2 sum_{j<k} rho_j^2) / n) of the ACF at each lag (0 at lag 0)."""
    assert n > 0 and z > 0, (n, z)
    r2 = np.nan_to_num(np.asarray(rho, float)[1:]) ** 2
    var = np.r_[0.0, (1 + 2 * np.r_[0.0, np.cumsum(r2)[:-1]]) / n]
    assert len(var) == len(rho)
    return z * np.sqrt(var)

def cross_null_halfwidth(rho_x: np.ndarray, rho_y: np.ndarray, n: int, z: float) -> float:
    """Half-width of the cross-correlation of two independent autocorrelated series (Bartlett).

    Var = (1 + 2 sum_{k>=1} rho_x(k) rho_y(k)) / n, the sum truncated at the lags given.
    """
    assert len(rho_x) == len(rho_y) and n > 0, (len(rho_x), len(rho_y), n)
    prod = np.nan_to_num(np.asarray(rho_x, float)[1:] * np.asarray(rho_y, float)[1:])
    var = max(1 + 2 * float(prod.sum()), 1.0) / n
    assert var > 0
    return z * float(np.sqrt(var))

# ============================================================
# BLOCK BOOTSTRAP
# ============================================================


def block_of(frames: np.ndarray, start: int, stop: int, n_blocks: int) -> np.ndarray:
    """Block of each frame: ``n_blocks`` blocks of equal length (+/- one frame) over [start, stop)."""
    frames = np.asarray(frames, np.int64)
    assert stop - start >= n_blocks >= 1, (start, stop, n_blocks)
    assert np.all((frames >= start) & (frames < stop)), "frame outside the window"
    return ((frames - start) * n_blocks) // (stop - start)


def block_sum(block: np.ndarray, values: np.ndarray, n_blocks: int) -> np.ndarray:
    """Sum of ``values`` (rows aligned with ``block``) within each block; shape (n_blocks, ...)."""
    values = np.asarray(values, float)
    assert len(block) == len(values), (len(block), len(values))
    out = np.zeros((n_blocks,) + values.shape[1:])
    np.add.at(out, block, values)
    return out


def resample_counts(rng: np.random.Generator, n_blocks: int, draws: int) -> np.ndarray:
    """How often each block is drawn, per bootstrap draw: shape (draws, n_blocks), rows sum to n_blocks."""
    assert n_blocks >= 2 and draws >= 1, (n_blocks, draws)
    idx = rng.integers(0, n_blocks, (draws, n_blocks))
    counts = np.stack([np.bincount(row, minlength=n_blocks) for row in idx]).astype(float)
    assert np.all(counts.sum(axis=1) == n_blocks)
    return counts


def combine(stats: Stats, weights: np.ndarray) -> Stats:
    """Weighted block sums: weights (n_blocks,) -> one estimate; (draws, n_blocks) -> one per draw."""
    assert weights.shape[-1] == next(iter(stats.values())).shape[0], weights.shape
    out = {k: np.tensordot(weights, v, axes=(-1, 0)) for k, v in stats.items()}
    assert set(out) == set(stats)
    return out


def estimate_with_band(stats: Stats, estimator: Estimator, counts: np.ndarray,
                       level: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Point estimate and the percentile band of ``estimator`` over the block resamples."""
    assert 0 < level < 1 and counts.ndim == 2, (level, counts.shape)
    tail = (1 - level) / 2
    # Empty bins (no pairs, no displacements at a lag) give NaN, not a warning.
    with np.errstate(divide="ignore", invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        value = estimator(combine(stats, np.ones(counts.shape[1])))
        draws = estimator(combine(stats, counts))
        lo, hi = np.nanquantile(draws, [tail, 1 - tail], axis=0)
    assert draws.shape[1:] == value.shape == lo.shape, (draws.shape, value.shape)
    return value, lo, hi

# ============================================================
# BLOCK STATISTICS
# ============================================================


def clouds(points: Points, sampled: np.ndarray, tracks: bool = False) -> List[np.ndarray]:
    """Positions (or, with ``tracks``, trajectory ids) at each sampled frame."""
    order = np.argsort(points.frame, kind="stable")
    frames, values = points.frame[order], (points.track if tracks else points.xy)[order]
    lo, hi = np.searchsorted(frames, sampled, "left"), np.searchsorted(frames, sampled, "right")
    out = [values[a:b] for a, b in zip(lo, hi)]
    assert len(out) == len(sampled)
    return out


def mixed_histogram(a: np.ndarray, b: np.ndarray, edges: np.ndarray, ids_a: Optional[np.ndarray] = None,
                    ids_b: Optional[np.ndarray] = None) -> Tuple[np.ndarray, int]:
    """Histogram and number of all pairs (a_i, b_j), leaving out pairs of one trajectory when ids are given."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros(len(edges) - 1), 0
    d = cdist(a, b)
    if ids_a is not None and ids_b is not None:
        assert len(ids_a) == len(a) and len(ids_b) == len(b)
        d = d[ids_a[:, None] != ids_b[None, :]]
    hist = np.histogram(d.ravel(), edges)[0].astype(float)
    assert hist.sum() <= d.size
    return hist, int(d.size)


def _add(stats: Stats, key: str, b: int, value: object, shape: Tuple[int, ...]) -> None:
    """Accumulate ``value`` into block ``b`` of ``stats[key]``, created as zeros of ``shape``."""
    if key not in stats:
        stats[key] = np.zeros(shape)
    stats[key][b] += value
    assert stats[key].shape == shape


def spatial_stats(cl: Dict[str, List[np.ndarray]], blocks: np.ndarray, cfg: CorrelationConfig,
                  size: Tuple[int, int], ids: Optional[Dict[str, List[np.ndarray]]] = None) -> Stats:
    """Per-block pair, time-mixed and nearest-neighbour sums for each sex and the cross terms.

    Parameters
    ----------
    cl : positions per sampled frame, for ``male`` and ``female``.
    blocks : block of each sampled frame.
    cfg, size : settings and frame (width, height), px.
    ids : trajectory ids per sampled frame, aligned with ``cl``. When given, the
        within-sex time-mixed baseline leaves out an animal paired with itself.

    Returns
    -------
    Block sums keyed ``<group>.<name>``; groups ``male``, ``female``, ``cross``,
    ``male_to_female`` and ``female_to_male``.
    """
    edges, nn_edges = np.asarray(cfg.pair_edges), np.asarray(cfg.nn_edges)
    nb, kp, kn = cfg.n_blocks, (cfg.n_blocks, len(edges) - 1), (cfg.n_blocks, len(nn_edges) - 1)
    shifts = [o // cfg.spatial_stride for o in cfg.mixed_offsets]
    assert all(o % cfg.spatial_stride == 0 for o in cfg.mixed_offsets), cfg.mixed_offsets
    stats: Stats = {}
    for t, b in enumerate(blocks):
        m, f = cl["male"][t], cl["female"][t]
        for group, a, other in (("male", m, None), ("female", f, None), ("cross", m, f)):
            n, w = pair_histograms(a, edges, size[0], size[1], other)
            _add(stats, f"{group}.same_n", b, n, kp)
            _add(stats, f"{group}.same_w", b, w, kp)
            pairs = len(a) * (len(a) - 1) / 2 if other is None else len(a) * len(other)
            _add(stats, f"{group}.same_tot", b, pairs, (nb,))
        for group, a, other in (("male", m, None), ("female", f, None),
                                ("male_to_female", m, f), ("female_to_male", f, m)):
            d = nearest_distances(a, other)
            _add(stats, f"{group}.nn_hist", b, np.histogram(d, nn_edges)[0], kn)
            _add(stats, f"{group}.nn_tot", b, len(d), (nb,))
        for s in shifts:
            if t + s >= len(blocks):
                continue
            m2, f2 = cl["male"][t + s], cl["female"][t + s]
            for group, a, other, sex in (("male", m, m2, "male"), ("female", f, f2, "female"),
                                         ("cross", m, f2, None), ("cross", f, m2, None)):
                own = (ids[sex][t], ids[sex][t + s]) if ids is not None and sex is not None else (None, None)
                mixed, total = mixed_histogram(a, other, edges, *own)
                _add(stats, f"{group}.mixed_n", b, mixed, kp)
                _add(stats, f"{group}.mixed_tot", b, total, (nb,))
    assert "cross.same_w" in stats and "male.nn_hist" in stats
    return stats


def motion_stats(points: Points, start: int, stop: int, cfg: CorrelationConfig, prefix: str) -> Stats:
    """Per-block displacement sums (MSD, alpha2, van Hove) and velocity products, by origin frame."""
    seg, _ = segments(points.track, points.frame)
    pos, nb = points.xy, cfg.n_blocks
    redges = np.asarray(cfg.radial_edges)
    stats: Stats = {}
    for j, lag in enumerate(cfg.motion_lags):
        i = lag_pairs(seg, points.frame, lag, cfg.motion_stride)
        r2 = np.sum((pos[i + lag] - pos[i]) ** 2, axis=1)
        b = block_of(points.frame[i], start, stop, nb)
        for name, v in (("n", np.ones(len(i))), ("r2", r2), ("r4", r2**2)):
            stats.setdefault(f"{prefix}.msd_{name}", np.zeros((nb, len(cfg.motion_lags))))[:, j] = block_sum(b, v, nb)
        if lag in cfg.vanhove_lags:
            r = np.sqrt(r2)
            assert np.all(r <= redges[-1]), "displacement past the last radial edge"
            stats[f"{prefix}.vh_{lag}"] = np.stack([np.histogram(r[b == k], redges)[0] for k in range(nb)]).astype(float)
    w = cfg.vacf_window
    for j, lag in enumerate(cfg.vacf_lags):
        i = lag_pairs(seg, points.frame, lag + w, cfg.motion_stride)
        v0 = (pos[i + w] - pos[i]) / (w * DT)
        vt = (pos[i + lag + w] - pos[i + lag]) / (w * DT)
        b = block_of(points.frame[i], start, stop, nb)
        parts = {"n": np.ones(len(i)), "v0x": v0[:, 0], "v0y": v0[:, 1], "vtx": vt[:, 0], "vty": vt[:, 1],
                 "v0vt": np.sum(v0 * vt, axis=1), "v0v0": np.sum(v0 * v0, axis=1), "vtvt": np.sum(vt * vt, axis=1)}
        for name, v in parts.items():
            stats.setdefault(f"{prefix}.vacf_{name}", np.zeros((nb, len(cfg.vacf_lags))))[:, j] = block_sum(b, v, nb)
    assert f"{prefix}.msd_n" in stats and f"{prefix}.vacf_n" in stats
    return stats

# ============================================================
# CURVES
# ============================================================


def _col(x: np.ndarray) -> np.ndarray:
    """A per-block (or per-draw) total, broadcast over bins."""
    return np.asarray(x)[..., None]


def _g(s: Stats, group: str, shell: np.ndarray, area: float) -> np.ndarray:
    """g(r): weighted pair counts over the uniform expectation pairs * shell / area."""
    return s[f"{group}.same_w"] / (_col(s[f"{group}.same_tot"]) * shell / area)


def _ratio(s: Stats, group: str) -> np.ndarray:
    """R(r): same-time pair-distance probability over the time-mixed one."""
    return (s[f"{group}.same_n"] / _col(s[f"{group}.same_tot"])) / (
        s[f"{group}.mixed_n"] / _col(s[f"{group}.mixed_tot"]))


def _msd(s: Stats, sex: str) -> np.ndarray:
    return s[f"{sex}.msd_r2"] / s[f"{sex}.msd_n"]


def _alpha2(s: Stats, sex: str) -> np.ndarray:
    return (s[f"{sex}.msd_r4"] / s[f"{sex}.msd_n"]) / (2 * _msd(s, sex) ** 2) - 1


def _vacf(s: Stats, sex: str) -> np.ndarray:
    """Connected VACF from sums: (<v0.vt> - <v0>.<vt>) / sqrt(var v0 var vt)."""
    p = {k: s[f"{sex}.vacf_{k}"] for k in ("n", "v0x", "v0y", "vtx", "vty", "v0vt", "v0v0", "vtvt")}
    n = p["n"]
    m0 = (p["v0x"] / n, p["v0y"] / n)
    mt = (p["vtx"] / n, p["vty"] / n)
    cov = p["v0vt"] / n - (m0[0] * mt[0] + m0[1] * mt[1])
    var0 = p["v0v0"] / n - (m0[0] ** 2 + m0[1] ** 2)
    vart = p["vtvt"] / n - (mt[0] ** 2 + mt[1] ** 2)
    return cov / np.sqrt(var0 * vart)


def _vanhove(s: Stats, sex: str, lag: int, widths: np.ndarray) -> np.ndarray:
    hist = s[f"{sex}.vh_{lag}"]
    return hist / (_col(hist.sum(axis=-1)) * widths)


def _nn_cdf(s: Stats, group: str) -> np.ndarray:
    return np.cumsum(s[f"{group}.nn_hist"], axis=-1) / _col(s[f"{group}.nn_tot"])


def _g_ratio(s: Stats, shell: np.ndarray, area: float) -> np.ndarray:
    return _g(s, "female", shell, area) / _g(s, "male", shell, area)


def _mixed_ratio(s: Stats) -> np.ndarray:
    return _ratio(s, "female") / _ratio(s, "male")


def _msd_ratio(s: Stats) -> np.ndarray:
    return _msd(s, "female") / _msd(s, "male")


def _alpha2_ratio(s: Stats) -> np.ndarray:
    return _alpha2(s, "female") / _alpha2(s, "male")


def _vacf_difference(s: Stats) -> np.ndarray:
    return _vacf(s, "female") - _vacf(s, "male")


def _nn_difference(s: Stats) -> np.ndarray:
    return _nn_cdf(s, "female") - _nn_cdf(s, "male")


def _windowed(values: np.ndarray, masks: np.ndarray) -> np.ndarray:
    """Sum of ``values`` over the bins of each window: (..., bins) -> (..., windows)."""
    assert masks.ndim == 2 and masks.shape[1] == values.shape[-1], (masks.shape, values.shape)
    return np.tensordot(values, masks.T.astype(float), axes=(-1, 0))


def _g_window(s: Stats, group: str, shell: np.ndarray, area: float, masks: np.ndarray) -> np.ndarray:
    """g over whole windows of separation: weighted pairs over the uniform expectation."""
    return _windowed(s[f"{group}.same_w"], masks) / (_col(s[f"{group}.same_tot"]) * (masks @ shell) / area)


def _ratio_window(s: Stats, group: str, masks: np.ndarray) -> np.ndarray:
    """R over whole windows of separation."""
    return (_windowed(s[f"{group}.same_n"], masks) / _col(s[f"{group}.same_tot"])) / (
        _windowed(s[f"{group}.mixed_n"], masks) / _col(s[f"{group}.mixed_tot"]))


def _g_window_ratio(s: Stats, shell: np.ndarray, area: float, masks: np.ndarray) -> np.ndarray:
    return _g_window(s, "female", shell, area, masks) / _g_window(s, "male", shell, area, masks)


def _ratio_window_ratio(s: Stats, masks: np.ndarray) -> np.ndarray:
    return _ratio_window(s, "female", masks) / _ratio_window(s, "male", masks)


def crossing(cdf: np.ndarray, x: np.ndarray, q: float) -> np.ndarray:
    """Where each CDF row (last axis, at points ``x``) first reaches ``q``, linearly interpolated; NaN if never."""
    cdf = np.asarray(cdf, float)
    assert cdf.shape[-1] == len(x) and 0 < q < 1, (cdf.shape, len(x), q)
    above = cdf >= q
    k = np.argmax(above, axis=-1)
    hit = np.take_along_axis(above, k[..., None], axis=-1)[..., 0]
    k0 = np.maximum(k - 1, 0)
    c1 = np.take_along_axis(cdf, k[..., None], axis=-1)[..., 0]
    c0 = np.where(k > 0, np.take_along_axis(cdf, k0[..., None], axis=-1)[..., 0], 0.0)
    x0 = np.where(k > 0, x[k0], 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        frac = np.where(c1 > c0, (q - c0) / (c1 - c0), 1.0)
    out = np.where(hit, x0 + frac * (x[k] - x0), np.nan)
    assert out.shape == cdf.shape[:-1]
    return out


def _nn_median(s: Stats, group: str, x: np.ndarray) -> np.ndarray:
    return crossing(_nn_cdf(s, group), x, 0.5)[..., None]


def _nn_median_ratio(s: Stats, x: np.ndarray) -> np.ndarray:
    return _nn_median(s, "female", x) / _nn_median(s, "male", x)

def curve_specs(cfg: CorrelationConfig, size: Tuple[int, int]) -> List[Spec]:
    """Every bootstrapped curve, for both sexes, the cross terms and the female/male ratios."""
    edges, nn_edges, redges = (np.asarray(e) for e in (cfg.pair_edges, cfg.nn_edges, cfg.radial_edges))
    r, shell, area = 0.5 * (edges[1:] + edges[:-1]), np.pi * np.diff(edges**2), float(size[0] * size[1])
    lag_s = np.asarray(cfg.motion_lags) * DT
    vh_x = np.sqrt(redges[1:] * np.maximum(redges[:-1], 1e-3))       # geometric bin centres
    specs: List[Spec] = []
    for g in ("male", "female", "cross"):
        specs.append(Spec("pair_correlation", g, r, partial(_g, group=g, shell=shell, area=area)))
        specs.append(Spec("time_mixed_ratio", g, r, partial(_ratio, group=g)))
    specs.append(Spec("pair_correlation", "ratio", r, partial(_g_ratio, shell=shell, area=area)))
    specs.append(Spec("time_mixed_ratio", "ratio", r, _mixed_ratio))
    for g in ("male", "female", "male_to_female", "female_to_male"):
        specs.append(Spec("nearest_neighbour_cdf", g, nn_edges[1:], partial(_nn_cdf, group=g)))
    for sex in SEXES:
        specs.append(Spec("msd", sex, lag_s, partial(_msd, sex=sex)))
        specs.append(Spec("alpha2", sex, lag_s, partial(_alpha2, sex=sex)))
        specs.append(Spec("vacf", sex, np.asarray(cfg.vacf_lags) * DT, partial(_vacf, sex=sex)))
        for lag in cfg.vanhove_lags:
            specs.append(Spec(f"van_hove_{lag}", sex, vh_x,
                              partial(_vanhove, sex=sex, lag=lag, widths=np.diff(redges))))
    specs.append(Spec("msd", "ratio", lag_s, _msd_ratio))
    specs.extend(comparison_specs(cfg, size))
    assert len({(sp.quantity, sp.group) for sp in specs}) == len(specs)
    return specs


def comparison_specs(cfg: CorrelationConfig, size: Tuple[int, int]) -> List[Spec]:
    """Female-male contrasts with paired bands, and window-averaged pair statistics.

    Windows of separation (``cfg.windows``) are summed before the ratio is taken,
    so their bands are those of the window statistic, not averages of bin bands.
    """
    edges, nn_edges = np.asarray(cfg.pair_edges), np.asarray(cfg.nn_edges)
    lo, hi = edges[:-1], edges[1:]
    masks = np.array([(lo >= a) & (hi <= b) for a, b in cfg.windows])
    assert np.all(masks.any(axis=1)), "a window holds no whole bin"
    centres = np.array([0.5 * (a + b) for a, b in cfg.windows])
    shell, area = np.pi * np.diff(edges**2), float(size[0] * size[1])
    lag_s = np.asarray(cfg.motion_lags) * DT
    specs = [Spec("alpha2", "ratio", lag_s, _alpha2_ratio),
             Spec("vacf", "difference", np.asarray(cfg.vacf_lags) * DT, _vacf_difference),
             Spec("nearest_neighbour_cdf", "difference", nn_edges[1:], _nn_difference)]
    for g in ("male", "female", "cross"):
        specs.append(Spec("pair_correlation_window", g, centres,
                          partial(_g_window, group=g, shell=shell, area=area, masks=masks)))
        specs.append(Spec("time_mixed_ratio_window", g, centres, partial(_ratio_window, group=g, masks=masks)))
    specs.append(Spec("pair_correlation_window", "ratio", centres,
                      partial(_g_window_ratio, shell=shell, area=area, masks=masks)))
    specs.append(Spec("time_mixed_ratio_window", "ratio", centres, partial(_ratio_window_ratio, masks=masks)))
    for g in ("male", "female", "male_to_female", "female_to_male"):
        specs.append(Spec("nearest_neighbour_median", g, np.zeros(1), partial(_nn_median, group=g, x=nn_edges[1:])))
    specs.append(Spec("nearest_neighbour_median", "ratio", np.zeros(1), partial(_nn_median_ratio, x=nn_edges[1:])))
    assert len(specs) == 16
    return specs


def density_curves(grids: Dict[str, np.ndarray], cfg: CorrelationConfig) -> pd.DataFrame:
    """Count and cell-density ACFs per sex (Bartlett bands) and male-female cross-correlations."""
    z = float(np.sqrt(2) * erfinv(cfg.level))     # two-sided normal quantile
    lag_s = np.arange(cfg.acf_maxlag + 1) * cfg.spatial_stride * DT
    rng = np.random.default_rng(cfg.seed + 1)
    own_lags = np.arange(cfg.acf_maxlag + 1)
    rows: List[pd.DataFrame] = []
    rhos: Dict[str, np.ndarray] = {}
    cells: Dict[str, np.ndarray] = {}
    for sex in SEXES:
        x = grids[sex].reshape(len(grids[sex]), -1).astype(float)
        count = x.sum(axis=1)
        residual = x - count[:, None] * (x.mean(axis=0) / max(count.mean(), 1e-12))[None, :]
        # One series: Bartlett band.
        for quantity, series in (("count_acf", count), ("count_acf_detrended", detrend(count))):
            rho = acf(series, cfg.acf_maxlag)
            rhos[f"{sex}.{quantity}"] = rho
            half = bartlett_halfwidth(rho, len(x), z)
            rows.append(_frame(quantity, sex, lag_s, rho, rho - half, rho + half, "bartlett"))
        # Pooled over cells: resample cells.
        for quantity, series in (("cell_acf", x), ("cell_acf_count_adjusted", residual)):
            c = series - series.mean(axis=0)
            cells[f"{sex}.{quantity}"] = c
            rho = acf(series, cfg.acf_maxlag)
            ss = (c * c).sum(axis=0)
            lo, hi = cell_bootstrap(lag_sums(c, c, own_lags), ss, ss, rng, cfg.draws, cfg.level)
            rows.append(_frame(quantity, sex, lag_s, rho, lo, hi, "cell_bootstrap"))
    rows.append(_count_cross(grids, rhos, cfg, z))
    m, f = cells["male.cell_acf"], cells["female.cell_acf"]
    lags, c = cross_correlation(m, f, cfg.acf_maxlag)
    lo, hi = cell_bootstrap(lag_sums(m, f, lags), (m * m).sum(axis=0), (f * f).sum(axis=0), rng, cfg.draws, cfg.level)
    rows.append(_frame("cell_cross_correlation", "cross", lags * cfg.spatial_stride * DT, c, lo, hi, "cell_bootstrap"))
    out = pd.concat(rows, ignore_index=True)
    assert set(out.band) <= {"bartlett", "null", "cell_bootstrap"}
    return out


def _count_cross(grids: Dict[str, np.ndarray], rhos: Dict[str, np.ndarray], cfg: CorrelationConfig,
                 z: float) -> pd.DataFrame:
    """Male-female count cross-correlation with the band of the independence null."""
    a, b = grids["male"].sum(axis=(1, 2)), grids["female"].sum(axis=(1, 2))
    lags, c = cross_correlation(a, b, cfg.acf_maxlag)
    # Widened by both series' own memory (Bartlett).
    null = cross_null_halfwidth(rhos["male.count_acf"], rhos["female.count_acf"], len(a), z) * np.ones(len(lags))
    out = _frame("count_cross_correlation", "cross", lags * cfg.spatial_stride * DT, c, -null, null, "null")
    assert len(out) == len(lags)
    return out


def _frame(quantity: str, group: str, x: np.ndarray, value: np.ndarray, lo: np.ndarray,
           hi: np.ndarray, band: str) -> pd.DataFrame:
    """Rows of the tidy curve table."""
    assert len(x) == len(value) == len(lo) == len(hi), (len(x), len(value))
    return pd.DataFrame({"quantity": quantity, "group": group, "x": x, "value": value,
                         "lo": lo, "hi": hi, "band": band})

# ============================================================
# ONE CAMERA
# ============================================================


def camera_curves(points: Dict[str, Points], window: Tuple[int, int], size: Tuple[int, int],
                  cfg: CorrelationConfig) -> pd.DataFrame:
    """All curves of one camera: bootstrapped spatial and motion curves, then the density curves.

    Parameters
    ----------
    points : trajectory points of ``male`` and ``female``.
    window : [start, stop) frames.
    size : frame (width, height), px.
    cfg : settings.

    Returns
    -------
    Tidy table: quantity, group, x, value, lo, hi, band.
    """
    start, stop = window
    assert set(points) == set(SEXES), set(points)
    first = -(-start // cfg.spatial_stride) * cfg.spatial_stride      # first multiple of the stride
    sampled = np.arange(first, stop, cfg.spatial_stride)
    cl = {sex: clouds(points[sex], sampled) for sex in SEXES}
    ids = {sex: clouds(points[sex], sampled, tracks=True) for sex in SEXES}
    stats = spatial_stats(cl, block_of(sampled, start, stop, cfg.n_blocks), cfg, size, ids)
    for sex in SEXES:
        stats.update(motion_stats(points[sex], start, stop, cfg, sex))
    counts = resample_counts(np.random.default_rng(cfg.seed), cfg.n_blocks, cfg.draws)
    rows = []
    for spec in curve_specs(cfg, size):
        value, lo, hi = estimate_with_band(stats, spec.estimator, counts, cfg.level)
        rows.append(_frame(spec.quantity, spec.group, spec.x, value, lo, hi, "bootstrap"))
    nx, ny = cfg.cells
    grids = {sex: np.array([np.histogram2d(q[:, 1], q[:, 0], bins=(ny, nx), range=((0, size[1]), (0, size[0])))[0]
                            for q in cl[sex]]) for sex in SEXES}
    out = pd.concat(rows + [density_curves(grids, cfg)], ignore_index=True)
    assert len(out) > 0 and out.quantity.nunique() >= 12
    return out


def camera_summary(points: Dict[str, Points], counts: Dict[str, Dict[str, float]],
                   window: Tuple[int, int]) -> Dict[str, Dict[str, float]]:
    """Per sex: points, tracks, interpolated share and mean crabs per frame."""
    n_frames = window[1] - window[0]
    out = {sex: dict(counts[sex], mean_per_frame=len(points[sex].frame) / n_frames) for sex in SEXES}
    assert all(v["mean_per_frame"] >= 0 for v in out.values())
    return out

# ============================================================
# COMMAND
# ============================================================


def main(argv: Optional[Sequence[str]] = None) -> int:
    """`crab analyze correlations RUN --out DIR`: curves and summary of every camera of a run."""
    from fiddler_crab.pipeline.config import load_run

    parser = argparse.ArgumentParser(prog="crab analyze correlations", description=__doc__.split("\n\n")[1])
    parser.add_argument("config", type=Path, help="run file whose <camera>/<sex>_bridge outputs to read")
    parser.add_argument("--out", type=Path, required=True, help="folder for correlations.csv and summary.json")
    parser.add_argument("--blocks", type=int, default=CorrelationConfig.n_blocks)
    parser.add_argument("--draws", type=int, default=CorrelationConfig.draws)
    parser.add_argument("--seed", type=int, default=CorrelationConfig.seed)
    args = parser.parse_args(argv)
    cfg = CorrelationConfig(n_blocks=args.blocks, draws=args.draws, seed=args.seed)
    run = load_run(args.config)
    tables, summary, inputs = [], {}, {}
    for cam in run.cameras:
        assert cam.size is not None, f"{cam.video_id}: the run file needs `size`"
        points, counts = {}, {}
        for sex in SEXES:
            path = run.output_root / cam.video_id / f"{sex}_bridge/observations.parquet"
            points[sex], counts[sex] = load_bridge_points(path)
            inputs[str(path)] = sha256(path)
        table = camera_curves(points, cam.frames, cam.size, cfg)
        tables.append(table.assign(camera=cam.video_id))
        summary[cam.video_id] = camera_summary(points, counts, cam.frames)
        print(f"{cam.video_id}: {len(table)} curve points", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    pd.concat(tables, ignore_index=True).to_csv(args.out / "correlations.csv", index=False)
    atomic_json(args.out / "summary.json", {"run": run.run_id, "window": list(run.cameras[0].frames),
                                            "config": asdict(cfg), "cameras": summary, "inputs_sha256": inputs})
    print(json.dumps(summary, indent=1), flush=True)
    print(f"wrote {args.out}", flush=True)
    return 0

# ============================================================
# __main__
# ============================================================

if __name__ == "__main__":
    raise SystemExit(main())
