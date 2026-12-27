#!/usr/bin/env python3

"""
Gated one-to-one linking of tracklet END endpoints to tracklet START endpoints.

For one video, every (END a, START b) pair separated by ``1 <= gap <= max_gap``
missing frames is a candidate; under the sqrt model, pairs whose body distance
exceeds the largest radius any gate could reach (``_prune_radius``) are dropped
before any per-pair work and only counted. Candidates pass a displacement gate and a
prediction-error gate, receive a cost, and are assigned one-to-one with a
Hungarian solve over an ``(m+n) x (m+n)`` matrix that mirrors
``body_first_tracklets.association`` (non-candidate cells ``1e9``, dummy
diagonals ``unmatched_cost``, dummy-dummy block 0). An assigned pair whose
runner-up competitor is within ``minimum_cost_margin`` is vetoed; competitors
that are chain-reachable (a plausible successor of b, or predecessor of a,
under the motion gates) do not count as runner-ups. Every
candidate produces exactly one ``LinkDecision`` audit row.

Two gate models (``cfg.gate_model``) set the gates and the cost scale. ``linear``
is the v001 behaviour: gates ``12 dt`` and ``18 dt`` px, cost in px per frame.
``sqrt`` uses the radius ``R = cfg.gate_radius(dt) + max(|v_a|, |v_b|) min(dt, h)``
for both gates and the cost, extrapolates velocities over at most
``h = prediction_horizon_frames``, and divides by ``R`` so the cost is
dimensionless, with a ``(1 + gap_penalty)^(gap-1)`` gap penalty. The thresholds
``max_assignment_cost``, ``unmatched_cost`` and ``minimum_cost_margin`` come
from ``cfg.cost_thresholds()`` (the ``*_sqrt`` fields under sqrt). Under sqrt,
linking is staged by gap (``cfg.link_stages``, shortest first) so a short-gap
link is fixed before longer gaps compete for its endpoints; an endpoint whose
assigned pair is margin-vetoed at one stage is not linkable at later stages.

Appearance cues (sqrt only, ``cfg.appearance_cues``): the whole-tracklet
carapace size and claw side on each Endpoint add
``size_weight * size_term + claw_side_weight * side_term`` to the cost
(``_cue_terms``), and a confident claw-side mismatch refuses the pair with
gate ``claw_side`` (after the motion gates, before ``max_cost``); such a pair
is neither assignable nor chain-reachable. A pair whose Shell->Shoulder axis
reverses across the gap while its Shell->Claw direction is kept (``_axis_flip``)
is a Shoulder flip, not a different claw side: its side term is 0 and it is not
vetoed; when it would otherwise have been vetoed its audit reason gains
``; axis_flip``. The linear model ignores the cues.

The assignment is solved per connected component of the assignable-pair graph;
non-candidate cells are never chosen at the optimum, so this equals the global
``(m+n) x (m+n)`` solve while keeping memory proportional to component size.

v004 options (all off by default):

* ``cfg.assignment = 'global'``: a single stage over gaps ``1..max_gap``
  (Jaqaman et al. 2008 gap closing), identical to ``link_stages=(max_gap,)``;
  no pair is ever excluded by an earlier stage, so no reason says "at stage".
* ``cfg.unmatched_cost_mode = 'adaptive'``: each component's dummy diagonal is
  ``adaptive_factor`` times its largest cost (``_adaptive_unmatched``) instead
  of the fixed ``unmatched_cost``; see ``_assign`` for the trade-off.
* ``cfg.cost_model = 'learned'``: the cost is ``-log p`` from a scorer over
  ``features.pair_features`` (``_pair_costs_learned``); the sqrt motion gates
  and the claw-side veto are unchanged, and the thresholds are
  ``cfg.cost_thresholds()`` (``-log`` of the configured probabilities; the
  ``max_cost`` gate is recomputed with ``np.log`` in ``_pair_costs_learned``).

Sam
10/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import math
from collections import defaultdict
from dataclasses import replace
from typing import Dict, List, Optional, Set, Tuple

# ----- numerics -----
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

# ----- local modules -----
from fiddler_crab.bridging.config import BridgeConfig
from fiddler_crab.bridging.types import NODES, SHOULDER, Endpoint, LinkDecision

# ============================================================
# CONSTANTS
# ============================================================

BIG = 1e9
GATE_DISPLACEMENT = 'displacement'
GATE_PREDICTION = 'prediction_error'
GATE_MAX_COST = 'max_cost'
GATE_CLAW_SIDE = 'claw_side'
AXIS_FLIP_NOTE = 'axis_flip'
CLAW = NODES.index('claw')


# ============================================================
# ENUMERATION
# ============================================================

def _sort_key(endpoint: Endpoint) -> Tuple[int, str]:
    """Deterministic ordering key: (frame, tracklet_id)."""
    return int(endpoint.frame), str(endpoint.tracklet_id)


def _check_inputs(ends: List[Endpoint], starts: List[Endpoint]) -> None:
    """Raise ValueError on mixed videos or duplicate tracklet ids per side."""
    videos = {e.video_id for e in ends} | {s.video_id for s in starts}
    if len(videos) > 1:
        raise ValueError(f"link_tracklets is per video; got {sorted(map(str, videos))}")
    for side, items in (('ends', ends), ('starts', starts)):
        ids = [e.tracklet_id for e in items]
        if len(set(ids)) != len(ids):
            raise ValueError(f"duplicate tracklet_id among {side}")


def _prune_radius(ends: List[Endpoint], starts: List[Endpoint], cfg: BridgeConfig) -> float:
    """
    Body distance beyond which no pair can pass the displacement gate.

    Sqrt: ``R_max = r(max_gap + 1) + v * min(max_gap + 1, h)`` with
    ``v = max(max_velocity_px_per_frame, fastest known endpoint speed)``
    (pipeline endpoints are clipped to the cap, so ``v`` is the cap), which
    bounds the extended radius ``R`` of every enumerable pair because ``r`` and
    ``min(dt, h)`` are non-decreasing in ``dt``. Linear: ``inf``; the v001 audit
    table keeps a row for every pair in the time window.

    Parameters
    ----------
    ends, starts : list of Endpoint
        Endpoints of one video.
    cfg : BridgeConfig
        Gate model, ``max_gap``, radius parameters, speed cap and horizon.

    Returns
    -------
    float
        ``R_max`` in px (``inf`` under linear).
    """
    if cfg.gate_model == 'linear':
        return math.inf
    assert cfg.gate_model == 'sqrt', f"unknown gate_model {cfg.gate_model!r}"
    speeds = [float(np.linalg.norm(np.asarray(p.vel, dtype=float)))
              for p in list(ends) + list(starts) if p.vel_known]
    v_max = max([float(cfg.max_velocity_px_per_frame)] + [v for v in speeds if math.isfinite(v)])
    dt = int(cfg.max_gap) + 1
    r_max = float(cfg.gate_radius(dt)) + v_max * min(dt, int(cfg.prediction_horizon_frames))
    assert r_max >= 0.0, "prefilter radius must be non-negative"
    return r_max


def _enumerate_pairs(ends: List[Endpoint], starts: List[Endpoint], max_gap: int,
                     r_max: float = math.inf) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Enumerate candidate (end, start) index pairs in deterministic order.

    Works per START frame: the ENDs ``2 .. max_gap + 1`` frames earlier form a
    contiguous slice of the sorted ends, and their distances to that frame's
    STARTs are one vectorised block. Pairs farther apart than ``r_max`` are
    counted but not returned.

    Parameters
    ----------
    ends, starts : list of Endpoint
        Already sorted by (frame, tracklet_id).
    max_gap : int
        Largest number of missing frames, ``>= 1``.
    r_max : float
        Keep only pairs with body distance ``<= r_max`` (``inf`` keeps all).

    Returns
    -------
    (I, J, n_pruned) : tuple
        Int64 indices into ``ends`` and ``starts`` (ends in order, then start
        frame ascending, then start tracklet_id) and the number of
        time-window pairs dropped for distance.
    """
    assert max_gap >= 1, "max_gap must be >= 1 for enumeration"
    assert not math.isnan(r_max) and r_max >= 0.0, "r_max must be a non-negative number"
    end_frames = np.array([int(e.frame) for e in ends], dtype=np.int64)
    start_frames = np.array([int(s.frame) for s in starts], dtype=np.int64)
    end_pos = np.array([np.asarray(e.pos, dtype=float) for e in ends]).reshape(-1, 2)
    start_pos = np.array([np.asarray(s.pos, dtype=float) for s in starts]).reshape(-1, 2)
    end_ids = np.array([e.tracklet_id for e in ends], dtype=object)
    start_ids = np.array([s.tracklet_id for s in starts], dtype=object)
    frames, first = np.unique(start_frames, return_index=True)
    bounds = np.append(first, len(starts))
    rows: List[np.ndarray] = []
    cols: List[np.ndarray] = []
    n_window = 0
    for f, lo, hi in zip(frames, bounds[:-1], bounds[1:]):
        a = int(np.searchsorted(end_frames, f - 1 - max_gap, side='left'))
        b = int(np.searchsorted(end_frames, f - 2, side='right'))
        if a >= b:
            continue
        keep = end_ids[a:b, None] != start_ids[None, lo:hi]
        n_window += int(keep.sum())
        if math.isfinite(r_max):
            dist = np.linalg.norm(start_pos[None, lo:hi] - end_pos[a:b, None], axis=2)
            keep &= dist <= r_max
        r, c = np.nonzero(keep)
        rows.append(r.astype(np.int64) + a)
        cols.append(c.astype(np.int64) + int(lo))
    I = np.concatenate(rows) if rows else np.zeros(0, dtype=np.int64)
    J = np.concatenate(cols) if cols else np.zeros(0, dtype=np.int64)
    order = np.lexsort((J, I))
    assert len(I) == len(J) <= n_window
    return I[order], J[order], n_window - len(I)


# ============================================================
# COSTS AND GATES
# ============================================================

def _shoulder_vectors(points: List[Endpoint]) -> np.ndarray:
    """Image-frame shoulder-shell vectors ``R(heading) @ offsets[1]``; NaN if unknown."""
    out = np.full((len(points), 2), np.nan)
    for k, p in enumerate(points):
        h = float(p.heading)
        off = np.asarray(p.offsets, dtype=float)[SHOULDER]
        if math.isfinite(h) and np.all(np.isfinite(off)):
            c, s = math.cos(h), math.sin(h)
            out[k] = (c * off[0] - s * off[1], s * off[0] + c * off[1])
    return out


def _stack(points: List[Endpoint]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stack positions (n,2), velocities (n,2) and vel_known (n,) of endpoints."""
    pos = np.array([np.asarray(p.pos, dtype=float) for p in points]).reshape(-1, 2)
    vel = np.array([np.asarray(p.vel, dtype=float) for p in points]).reshape(-1, 2)
    known = np.array([bool(p.vel_known) for p in points], dtype=bool)
    assert pos.shape == vel.shape == (len(points), 2)
    return pos, vel, known


def _pair_geometry(ends: List[Endpoint], starts: List[Endpoint], rows: np.ndarray,
                   cols: np.ndarray, horizon: Optional[int],
                   cap: float) -> Tuple[np.ndarray, ...]:
    """
    Frame separation, displacement, prediction error and shoulder change per pair.

    Parameters
    ----------
    ends, starts : list of Endpoint
        Sorted endpoints.
    rows, cols : np.ndarray
        Candidate indices from ``_enumerate_pairs``.
    horizon : int or None
        Frames over which endpoint velocities are extrapolated, capped at
        ``dt``; ``None`` extrapolates over the full ``dt`` (linear model).
    cap : float
        Shoulder-vector change cap in px.

    Returns
    -------
    (dt, dist, err, shoulder) : tuple of np.ndarray
        ``dt`` int64 frames between END and START; ``dist`` ``|p_b - p_a|``;
        ``err`` mean forward/backward prediction error over the known
        velocities (``dist`` when neither is known); ``shoulder``
        ``min(|u_a - u_b|, cap)`` in px, 0 when either vector is unknown.
    """
    pa, va, ka = (x[rows] for x in _stack(ends))
    pb, vb, kb = (x[cols] for x in _stack(starts))
    dt = (np.array([s.frame for s in starts], dtype=np.int64)[cols]
          - np.array([e.frame for e in ends], dtype=np.int64)[rows])
    assert np.all(dt >= 2), "candidate pairs must have gap >= 1"
    steps = dt if horizon is None else np.minimum(dt, int(horizon))
    t = steps.astype(float)[:, None]
    dist = np.linalg.norm(pb - pa, axis=1)
    forward = np.linalg.norm(pb - (pa + va * t), axis=1)
    backward = np.linalg.norm(pa - (pb - vb * t), axis=1)
    n_known = ka.astype(float) + kb.astype(float)
    summed = np.where(ka, forward, 0.0) + np.where(kb, backward, 0.0)
    err = np.where(n_known > 0, summed / np.maximum(n_known, 1.0), dist)
    ua = _shoulder_vectors(ends)[rows]
    ub = _shoulder_vectors(starts)[cols]
    du = np.linalg.norm(ua - ub, axis=1)
    shoulder = np.where(np.isfinite(du), np.minimum(np.nan_to_num(du, nan=0.0),
                                                    cap), 0.0)
    return dt, dist, err, shoulder


def _gate_labels(cost: np.ndarray, disp_ok: np.ndarray, err_ok: np.ndarray,
                 max_cost: float, side_veto: Optional[np.ndarray] = None) -> np.ndarray:
    """First failing gate per pair: displacement, prediction error, claw side, max cost."""
    gate = np.full(len(cost), '', dtype=object)
    gate[~(np.isfinite(cost) & (cost <= max_cost))] = GATE_MAX_COST
    if side_veto is not None:
        gate[np.asarray(side_veto, dtype=bool)] = GATE_CLAW_SIDE
    gate[~err_ok] = GATE_PREDICTION
    gate[~disp_ok] = GATE_DISPLACEMENT
    return gate


def _pair_costs_linear(ends: List[Endpoint], starts: List[Endpoint], rows: np.ndarray,
                       cols: np.ndarray, cfg: BridgeConfig) -> Tuple[np.ndarray, ...]:
    """
    Legacy (v001) gates and per-frame-equivalent cost, unchanged.

    Gates ``dist <= max_body_displacement_px * dt`` and
    ``err <= max_prediction_error_px * dt`` (velocities extrapolated over the
    full ``dt``); cost ``(1-w) dist/dt + w err/dt + w_s min(|du|, cap)`` in px
    per frame; ``max_cost`` gate at ``cfg.max_assignment_cost``.

    Returns
    -------
    (dt, cost, gate) : tuple of np.ndarray
        As for ``_pair_costs``.
    """
    dt, dist, err, shoulder = _pair_geometry(ends, starts, rows, cols, None,
                                             cfg.shoulder_vector_cost_cap_px)
    w = cfg.motion_weight
    cost = (1 - w) * dist / dt + w * err / dt + cfg.shoulder_vector_weight * shoulder
    disp_ok = dist <= cfg.max_body_displacement_px * dt
    err_ok = err <= cfg.max_prediction_error_px * dt
    return dt, cost, _gate_labels(cost, disp_ok, err_ok, cfg.max_assignment_cost)


def _sqrt_extended_radius(cfg: BridgeConfig, dt: np.ndarray, speed: np.ndarray) -> np.ndarray:
    """
    Extended search radius of the sqrt model, ``R = r(dt) + speed * min(dt, h)``.

    The Brownian term ``r(dt) = cfg.gate_radius(dt)`` is extended by directed
    motion over the capped horizon ``h = cfg.prediction_horizon_frames``
    (u-track "directed + Brownian"), so a crab walking into a gap still passes.

    Parameters
    ----------
    cfg : BridgeConfig
        Radius parameters and prediction horizon.
    dt : np.ndarray
        Frames between END and START per pair.
    speed : np.ndarray
        ``max(|v_a|, |v_b|)`` in px/frame per pair (an endpoint whose velocity
        is unknown contributes 0), which keeps ``R`` time-reversal symmetric.

    Returns
    -------
    np.ndarray
        Radius ``R`` in px per pair.
    """
    dt = np.asarray(dt)
    steps = np.minimum(dt, int(cfg.prediction_horizon_frames)).astype(float)
    out = np.asarray(cfg.gate_radius(dt), dtype=float) + np.asarray(speed, dtype=float) * steps
    assert out.shape == dt.shape, "radius must be per pair"
    return out


def _axis_unit_vectors(points: List[Endpoint]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Image-frame unit vectors Shell->Shoulder ``u`` and Shell->Claw ``c`` per endpoint.

    ``u = (cos h, sin h)`` with ``h = Endpoint.heading``; ``c = R(h) @
    offsets[claw]``, normalised. Rows are NaN when the heading is unknown, and
    ``c`` also when the claw offset is unknown or zero.
    """
    u = np.full((len(points), 2), np.nan)
    c = np.full((len(points), 2), np.nan)
    for k, p in enumerate(points):
        h = float(p.heading)
        if not math.isfinite(h):
            continue
        cos_h, sin_h = math.cos(h), math.sin(h)
        u[k] = (cos_h, sin_h)
        off = np.asarray(p.offsets, dtype=float)[CLAW]
        claw = np.array([cos_h * off[0] - sin_h * off[1], sin_h * off[0] + cos_h * off[1]])
        norm = float(np.linalg.norm(claw))
        if np.all(np.isfinite(claw)) and norm > 0.0:
            c[k] = claw / norm
    return u, c


def _axis_flip(ends: List[Endpoint], starts: List[Endpoint], rows: np.ndarray,
               cols: np.ndarray) -> np.ndarray:
    """
    Pairs whose body axis reverses across the gap while the claw stays put.

    True iff ``u_a . u_b < 0`` and ``c_a . c_b > 0`` (``_axis_unit_vectors`` of
    END ``a = ends[rows]`` and START ``b = starts[cols]``): the Shell->Shoulder
    axis reversed but the Shell->Claw direction did not, which is a Shoulder
    keypoint flip of one crab, not a claw on the other side. False when any
    vector is unknown. Symmetric in a and b.
    """
    ua, ca = (x[rows] for x in _axis_unit_vectors(ends))
    ub, cb = (x[cols] for x in _axis_unit_vectors(starts))
    with np.errstate(invalid='ignore'):
        flip = (np.sum(ua * ub, axis=1) < 0.0) & (np.sum(ca * cb, axis=1) > 0.0)
    assert flip.shape == rows.shape
    return flip


def _cue_terms(ends: List[Endpoint], starts: List[Endpoint], rows: np.ndarray,
               cols: np.ndarray, cfg: BridgeConfig) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(size_term, side_term, side_veto)`` of :func:`_cue_terms_full`."""
    size_term, side_term, side_veto, _ = _cue_terms_full(ends, starts, rows, cols, cfg)
    return size_term, side_term, side_veto


def _cue_terms_full(ends: List[Endpoint], starts: List[Endpoint], rows: np.ndarray,
                    cols: np.ndarray, cfg: BridgeConfig) -> Tuple[np.ndarray, ...]:
    """
    Appearance cue terms of each candidate pair (END ``a = ends[rows]``, START ``b = starts[cols]``).

    With carapace sizes ``L`` over ``n`` frames and mean claw sides ``s`` over
    ``n_s`` frames (``Endpoint.size_px/size_n/claw_side/claw_side_n``):

    * ``size_term = min(size_cost_cap, |L_a - L_b| / sqrt(size_scale_px^2
      + (size_noise_px^2/n_a + size_noise_px^2/n_b)))``, 0 unless both ``n > 0``;
    * ``side_term = max(0, -s_a s_b) * (min(1, n_s,a/k) * min(1, n_s,b/k))`` with
      ``k = claw_side_min_frames``, 0 unless both ``n_s > 0``; the confidence
      factor keeps a few-frame side estimate from carrying the full weight and
      is 1 once both sides have ``n_s >= k``;
    * ``side_veto`` iff both ``|s| >= claw_side_confidence``, both
      ``n_s >= claw_side_min_frames`` and ``s_a s_b < 0``;
    * axis flip (``_axis_flip``: ``u_a . u_b < 0`` and ``c_a . c_b > 0``): the
      claw-side sign reversed because the Shoulder flipped, so ``side_term = 0``
      and ``side_veto = False``; ``suppressed`` marks the pairs whose veto was
      lifted this way.

    All four are symmetric under exchanging a and b.

    Parameters
    ----------
    ends, starts : list of Endpoint
        Sorted endpoints.
    rows, cols : np.ndarray
        Candidate indices from ``_enumerate_pairs``.
    cfg : BridgeConfig
        ``size_*`` and ``claw_side_*`` parameters.

    Returns
    -------
    (size_term, side_term, side_veto, suppressed) : tuple of np.ndarray
        Float terms in ``[0, size_cost_cap]`` and ``[0, 1]``, the bool veto
        mask and the bool mask of vetoes lifted by an axis flip.
    """
    def cues(points: List[Endpoint], idx: np.ndarray) -> Tuple[np.ndarray, ...]:
        size = np.array([float(p.size_px) for p in points], dtype=float).reshape(-1)[idx]
        size_n = np.array([int(p.size_n) for p in points], dtype=np.int64).reshape(-1)[idx]
        side = np.array([float(p.claw_side) for p in points], dtype=float).reshape(-1)[idx]
        side_n = np.array([int(p.claw_side_n) for p in points], dtype=np.int64).reshape(-1)[idx]
        return size, size_n, side, side_n

    la, na, sa, nsa = cues(ends, rows)
    lb, nb, sb, nsb = cues(starts, cols)
    sized = (na > 0) & (nb > 0) & np.isfinite(la) & np.isfinite(lb)
    noise2 = float(cfg.size_noise_px) ** 2
    with np.errstate(divide='ignore', invalid='ignore'):
        spread = np.sqrt(float(cfg.size_scale_px) ** 2 + (noise2 / na + noise2 / nb))
        z = np.abs(la - lb) / spread
    size_term = np.where(sized, np.minimum(float(cfg.size_cost_cap), np.nan_to_num(z, nan=0.0)), 0.0)
    conf, need = float(cfg.claw_side_confidence), int(cfg.claw_side_min_frames)
    sided = (nsa > 0) & (nsb > 0)
    product = sa * sb
    weight = np.minimum(1.0, nsa / need) * np.minimum(1.0, nsb / need)   # commutative: exactly symmetric
    flip = _axis_flip(ends, starts, rows, cols)
    side_term = np.where(sided & ~flip, np.maximum(0.0, -product) * weight, 0.0)
    raw_veto = ((np.abs(sa) >= conf) & (np.abs(sb) >= conf) & (nsa >= need) & (nsb >= need)
                & (product < 0))
    side_veto = raw_veto & ~flip
    suppressed = raw_veto & flip
    assert size_term.shape == side_term.shape == side_veto.shape == suppressed.shape == rows.shape
    return size_term, side_term, side_veto, suppressed


def _cue_columns(ends: List[Endpoint], starts: List[Endpoint], rows: np.ndarray,
                 cols: np.ndarray, cfg: BridgeConfig) -> Tuple[np.ndarray, ...]:
    """``(size_term, side_term, suppressed)`` for the audit rows.

    NaN, NaN and False under linear or with cues off.
    """
    if cfg.gate_model != 'sqrt' or not cfg.appearance_cues:
        return (np.full(len(rows), np.nan), np.full(len(rows), np.nan),
                np.zeros(len(rows), dtype=bool))
    size_term, side_term, _, suppressed = _cue_terms_full(ends, starts, rows, cols, cfg)
    return size_term, side_term, suppressed


def _sqrt_gate_terms(ends: List[Endpoint], starts: List[Endpoint], rows: np.ndarray,
                     cols: np.ndarray, cfg: BridgeConfig) -> Tuple[np.ndarray, ...]:
    """
    Geometry, extended radius and motion gates of the sqrt model per pair.

    Parameters
    ----------
    ends, starts : list of Endpoint
        Sorted endpoints.
    rows, cols : np.ndarray
        Candidate indices from ``_enumerate_pairs``.
    cfg : BridgeConfig
        Radius parameters, prediction horizon, error ratio and shoulder cap.

    Returns
    -------
    (dt, dist, err, shoulder, radius, speed, disp_ok, err_ok) : tuple of np.ndarray
        ``dt, dist, err, shoulder`` of ``_pair_geometry`` (velocities
        extrapolated over ``min(dt, h)`` frames); ``speed = max(|v_a|, |v_b|)``
        over known velocities; ``radius`` the extended radius
        ``R = cfg.gate_radius(dt) + speed min(dt, h)``; ``disp_ok = dist <= R``
        and ``err_ok = err <= prediction_error_ratio * R``.
    """
    cap = cfg.shoulder_vector_cost_cap_px
    dt, dist, err, shoulder = _pair_geometry(ends, starts, rows, cols,
                                             cfg.prediction_horizon_frames, cap)
    _, va, ka = (x[rows] for x in _stack(ends))
    _, vb, kb = (x[cols] for x in _stack(starts))
    speed = np.maximum(np.where(ka, np.linalg.norm(va, axis=1), 0.0),
                       np.where(kb, np.linalg.norm(vb, axis=1), 0.0))
    radius = _sqrt_extended_radius(cfg, dt, speed)
    disp_ok = dist <= radius
    err_ok = err <= cfg.prediction_error_ratio * radius
    assert disp_ok.shape == err_ok.shape == rows.shape
    return dt, dist, err, shoulder, radius, speed, disp_ok, err_ok


def _pair_costs_sqrt(ends: List[Endpoint], starts: List[Endpoint], rows: np.ndarray,
                     cols: np.ndarray, cfg: BridgeConfig) -> Tuple[np.ndarray, ...]:
    """
    Speed-extended sub-linear radius, capped horizon, dimensionless cost.

    With ``h = cfg.prediction_horizon_frames`` and the extended radius
    ``R = cfg.gate_radius(dt) + max(|v_a|, |v_b|) min(dt, h)``: gates
    ``dist <= R`` and ``err <= prediction_error_ratio * R`` (velocities
    extrapolated over ``min(dt, h)`` frames; ``_sqrt_gate_terms``); cost
    ``[(1-w) dist + w err] / R * (1 + gap_penalty)^(dt-2) + w_s min(|du|, cap)/cap``,
    so a 1-frame gap (``dt = 2``) carries no penalty; with
    ``cfg.appearance_cues`` the cost gains
    ``size_weight * size_term + claw_side_weight * side_term`` and a
    ``side_veto`` pair fails the ``claw_side`` gate (``_cue_terms``);
    ``max_cost`` gate at ``cfg.cost_thresholds()['max_assignment_cost']``.

    Returns
    -------
    (dt, cost, gate) : tuple of np.ndarray
        As for ``_pair_costs``.
    """
    cap = cfg.shoulder_vector_cost_cap_px
    dt, dist, err, shoulder, radius, _, disp_ok, err_ok = _sqrt_gate_terms(ends, starts, rows,
                                                                            cols, cfg)
    penalty = (1.0 + cfg.gap_penalty) ** (dt.astype(float) - 2.0)
    w = cfg.motion_weight
    with np.errstate(divide='ignore', invalid='ignore'):
        motion = ((1 - w) * dist + w * err) / radius * penalty
        shape = shoulder / cap if cap > 0 else np.zeros_like(shoulder)
    cost = motion + cfg.shoulder_vector_weight * shape
    side_veto = None
    if cfg.appearance_cues:
        size_term, side_term, side_veto = _cue_terms(ends, starts, rows, cols, cfg)
        cost = cost + cfg.size_weight * size_term + cfg.claw_side_weight * side_term
    max_cost = cfg.cost_thresholds()['max_assignment_cost']
    return dt, cost, _gate_labels(cost, disp_ok, err_ok, max_cost, side_veto)


def _pair_costs_learned(ends: List[Endpoint], starts: List[Endpoint], rows: np.ndarray,
                        cols: np.ndarray, cfg: BridgeConfig, scorer) -> Tuple[np.ndarray, ...]:
    """
    Learned cost ``-log p`` with the sqrt motion gates and claw-side veto (v004).

    The motion gates (``_sqrt_gate_terms``) and, with ``cfg.appearance_cues``,
    the claw-side veto (``_cue_terms``) are exactly those of
    ``_pair_costs_sqrt``. The features of ``features.pair_features``
    (evaluated with ``cost_model='hand'``), restricted by name to the
    columns of ``scorer.feature_names`` (an ordered subset of
    ``features.FEATURE_NAMES``, v005), of the pairs that pass both motion
    gates are scored by ``scorer.cost``; pairs failing a motion gate get a NaN
    cost (their audit rows report NaN under either model) and are not scored.
    ``max_cost`` gate at ``-np.log(cfg.learned_min_probability)``, computed
    here with the same ``np.log`` the scorer uses for ``-log p`` (not
    ``cfg.cost_thresholds()``, whose ``math.log`` can differ by one ulp), so a
    pair is refused ``max_cost`` iff ``p < learned_min_probability``.

    Parameters
    ----------
    ends, starts, rows, cols, cfg :
        As for ``_pair_costs``; ``cfg.cost_model == 'learned'``.
    scorer : fiddler_crab.bridging.scorer.Scorer
        ``feature_names`` must be an ordered subset of
        ``features.FEATURE_NAMES`` (``features.check_feature_subset``);
        ``cost(X)`` takes ``(n, len(feature_names))`` and returns a finite
        ``-log p`` per row.

    Returns
    -------
    (dt, cost, gate) : tuple of np.ndarray
        As for ``_pair_costs``.

    Raises
    ------
    ValueError
        If ``scorer`` is None or its feature names are not an ordered subset
        of ``features.FEATURE_NAMES`` (unknown, repeated or permuted names).
    """
    from fiddler_crab.bridging import features    # lazy: features builds on this module
    if scorer is None:
        raise ValueError("cost_model 'learned' requires a scorer")
    idx = features.check_feature_subset(scorer.feature_names)
    dt, _, _, _, _, _, disp_ok, err_ok = _sqrt_gate_terms(ends, starts, rows, cols, cfg)
    side_veto = _cue_terms(ends, starts, rows, cols, cfg)[2] if cfg.appearance_cues else None
    X_full, _ = features.pair_features(ends, starts, rows, cols, replace(cfg, cost_model='hand'))
    X = np.asarray(X_full, dtype=float)[:, list(idx)]
    assert X.shape == (len(rows), len(idx)), "one row per pair, one column per scorer feature"
    motion_ok = disp_ok & err_ok
    cost = np.full(len(rows), np.nan)
    if motion_ok.any():
        scored = np.asarray(scorer.cost(X[motion_ok]), dtype=float)
        assert scored.shape == (int(motion_ok.sum()),), "scorer.cost must return one value per row"
        assert np.all(np.isfinite(scored)), "scorer.cost must be finite on motion-gated pairs"
        cost[motion_ok] = scored
    max_cost = float(-np.log(cfg.learned_min_probability))     # same np.log as scorer.cost
    return dt, cost, _gate_labels(cost, disp_ok, err_ok, max_cost, side_veto)


def _pair_costs(ends: List[Endpoint], starts: List[Endpoint], rows: np.ndarray,
                cols: np.ndarray, cfg: BridgeConfig, *, scorer=None) -> Tuple[np.ndarray, ...]:
    """
    Compute dt, cost and the first failing gate for each candidate pair.

    Parameters
    ----------
    ends, starts : list of Endpoint
        Sorted endpoints.
    rows, cols : np.ndarray
        Candidate indices from ``_enumerate_pairs``.
    cfg : BridgeConfig
        Gate model, cost model, gate thresholds and cost weights.
    scorer : fiddler_crab.bridging.scorer.Scorer, optional
        Required when ``cfg.cost_model == 'learned'`` (``_pair_costs_learned``);
        ignored otherwise.

    Returns
    -------
    (dt, cost, gate) : tuple of np.ndarray
        ``dt`` int64; ``cost`` float64 (finite whenever both motion gates pass;
        NaN where one fails under the learned model);
        ``gate`` object array holding '' (passed all gates), 'displacement',
        'prediction_error', 'claw_side' (sqrt with cues only) or 'max_cost'.
        A 'claw_side' pair keeps its finite cost here; its audit row reports
        NaN. ``cost`` is px per frame under the
        linear model, a fraction of the extended radius under the sqrt model
        and ``-log p`` under the learned cost model.

    Raises
    ------
    ValueError
        If ``cfg.cost_model == 'learned'`` and ``scorer`` is None or its
        ``feature_names`` are not an ordered subset of ``features.FEATURE_NAMES``.
    """
    if cfg.cost_model == 'learned':
        if scorer is None:
            raise ValueError("cost_model 'learned' requires a scorer")
        return _pair_costs_learned(ends, starts, rows, cols, cfg, scorer)
    if cfg.gate_model == 'linear':
        return _pair_costs_linear(ends, starts, rows, cols, cfg)
    assert cfg.gate_model == 'sqrt', f"unknown gate_model {cfg.gate_model!r}"
    return _pair_costs_sqrt(ends, starts, rows, cols, cfg)


# ============================================================
# ASSIGNMENT
# ============================================================

def _solve_component(rows: np.ndarray, cols: np.ndarray, cost: np.ndarray,
                     unmatched_cost: float) -> List[int]:
    """
    Hungarian solve on one component's ``(m+n) x (m+n)`` matrix.

    Parameters
    ----------
    rows, cols : np.ndarray
        Global end/start indices of the component's assignable pairs.
    cost : np.ndarray
        Costs of those pairs.
    unmatched_cost : float
        Dummy-diagonal cost of leaving an end or a start unmatched.

    Returns
    -------
    list of int
        Positions (into ``rows``) of the pairs assigned to each other.
    """
    end_ids, r = np.unique(rows, return_inverse=True)
    start_ids, c = np.unique(cols, return_inverse=True)
    m, n = len(end_ids), len(start_ids)
    assert m >= 1 and n >= 1
    matrix = np.full((m + n, m + n), BIG, dtype=float)
    matrix[r, c] = cost
    matrix[np.arange(m), n + np.arange(m)] = unmatched_cost
    matrix[m + np.arange(n), np.arange(n)] = unmatched_cost
    matrix[m:, n:] = 0.0
    lookup = {(int(a), int(b)): k for k, (a, b) in enumerate(zip(r, c))}
    chosen: List[int] = []
    for i, j in zip(*linear_sum_assignment(matrix)):
        if i < m and j < n and (int(i), int(j)) in lookup:
            chosen.append(lookup[(int(i), int(j))])
    return chosen


def _adaptive_unmatched(cost: np.ndarray, factor: float) -> float:
    """
    Adaptive dummy-diagonal cost of one component: ``factor * max(finite cost)``.

    Jaqaman et al. (2008) price "leave unmatched" at 1.05 times the largest
    cost of the gap-closing matrix; here the price is set per connected
    component of assignable pairs.

    Parameters
    ----------
    cost : np.ndarray
        Costs of the component's pairs; at least one must be finite.
    factor : float
        ``cfg.adaptive_factor`` (``>= 1``).

    Returns
    -------
    float
        The dummy cost, ``>=`` every finite cost of the component (costs are
        non-negative under every cost model).
    """
    cost = np.asarray(cost, dtype=float)
    finite = cost[np.isfinite(cost)]
    assert finite.size >= 1, "adaptive dummy needs at least one finite cost"
    out = float(factor) * float(finite.max())
    assert np.all(finite <= out), "adaptive dummy must not undercut a finite cost"
    return out


def _assign(rows: np.ndarray, cols: np.ndarray, cost: np.ndarray, assignable: np.ndarray,
            m: int, unmatched_cost: float, *, mode: str = 'fixed',
            factor: float = 1.05) -> np.ndarray:
    """
    Boolean mask of pairs chosen by the one-to-one assignment (per component).

    Parameters
    ----------
    rows, cols, cost : np.ndarray
        Pair indices (into the sorted ends and starts) and costs.
    assignable : np.ndarray
        Mask of pairs that passed every gate.
    m : int
        Number of ends (offsets the start nodes of the component graph).
    unmatched_cost : float
        Dummy-diagonal cost under ``mode='fixed'``.
    mode : {'fixed', 'adaptive'}
        ``cfg.unmatched_cost_mode``. ``'adaptive'`` prices each connected
        component's dummy diagonal at ``_adaptive_unmatched(component costs,
        factor)`` instead of ``unmatched_cost``.
    factor : float
        ``cfg.adaptive_factor``, used under ``'adaptive'`` only.

    Returns
    -------
    np.ndarray
        Bool mask, one-to-one on ends and starts.

    Notes
    -----
    Trade-off: a pair is preferred to leaving both endpoints unmatched iff
    ``c < 2 * dummy``. Under adaptive pricing a lone gated pair always links
    (``c < 2 * factor * c``), so ``max_assignment_cost`` and the margin veto
    carry all of the safety. With the shipped fixed sqrt values (dummy 0.6,
    max cost 1.0) a lone gated pair already always links (``c <= 1.0 < 1.2``),
    so the two modes differ only inside contested components, where the
    dummy sets how much total cost a second link may add before the solver
    prefers to leave an endpoint unmatched.

    Degenerate case: under adaptive pricing a component whose costs are all
    0 gets a dummy of 0 too, so linking and leaving unmatched tie; a lone
    pair then links only through the solver's tie-breaking, and a contested
    zero-cost component is resolved arbitrarily. Costs of exactly 0 arise
    under the learned cost model when a probability is exactly 1.
    """
    assert mode in ('fixed', 'adaptive'), f"unknown unmatched_cost_mode {mode!r}"
    assigned = np.zeros(len(rows), dtype=bool)
    idx = np.flatnonzero(assignable)
    if idx.size == 0:
        return assigned
    n_nodes = m + int(cols.max()) + 1
    graph = coo_matrix((np.ones(idx.size), (rows[idx], m + cols[idx])),
                       shape=(n_nodes, n_nodes))
    _, labels = connected_components(graph, directed=False)
    groups: Dict[int, List[int]] = defaultdict(list)
    for k in idx:
        groups[int(labels[rows[k]])].append(int(k))
    for members in groups.values():
        sub = np.asarray(members, dtype=np.int64)
        dummy = (unmatched_cost if mode == 'fixed'
                 else _adaptive_unmatched(cost[sub], factor))
        for local in _solve_component(rows[sub], cols[sub], cost[sub], dummy):
            assigned[sub[local]] = True
    assert len(set(rows[assigned])) == len(set(cols[assigned])) == int(assigned.sum())
    return assigned


# ============================================================
# DECISIONS
# ============================================================

def _runner_up(k: int, rows: np.ndarray, cols: np.ndarray, gated_cost: np.ndarray,
               by_row: Dict[int, List[int]], by_col: Dict[int, List[int]],
               chain: Tuple[np.ndarray, np.ndarray, Set[Tuple[str, str]]]) -> Tuple[float, int]:
    """
    Runner-up cost for assigned pair k over non-chain-reachable competitors.

    Parameters
    ----------
    k : int
        Index of the assigned pair (a, b).
    rows, cols, gated_cost : np.ndarray
        Pair indices and costs (``inf`` where a motion gate failed).
    by_row, by_col : dict
        Pair indices grouped by end index and by start index.
    chain : tuple
        (end tracklet ids, start tracklet ids, set of motion-gated
        (end_id, start_id) pairs). A row competitor (a, c) is ignored when
        (b, c) is motion-gated; a column competitor (d, b) is ignored when
        (d, a) is motion-gated.

    Returns
    -------
    (runner_up, n_ignored) : tuple of (float, int)
        Minimum competitor cost (NaN if none) and number of motion-gated
        competitors ignored as chain-reachable.
    """
    end_ids, start_ids, gated = chain
    a, b = end_ids[rows[k]], start_ids[cols[k]]
    kept: List[float] = []
    ignored = 0
    for q in by_row[int(rows[k])] + by_col[int(cols[k])]:
        if q == k or not math.isfinite(float(gated_cost[q])):
            continue
        if rows[q] == rows[k]:
            reachable = (b, start_ids[cols[q]]) in gated
        else:
            reachable = (end_ids[rows[q]], a) in gated
        if reachable:
            ignored += 1
        else:
            kept.append(float(gated_cost[q]))
    assert ignored + len(kept) <= len(by_row[int(rows[k])]) + len(by_col[int(cols[k])])
    return (min(kept) if kept else math.nan), ignored


def _fmt(x: float) -> str:
    """Format a cost for reason strings."""
    return f"{x:.4f}"


def _motion_gated(rows: np.ndarray, cols: np.ndarray, gate: np.ndarray,
                  ids: Tuple[np.ndarray, np.ndarray]) -> Set[Tuple[str, str]]:
    """(end_id, start_id) pairs passing the motion gates and the claw-side veto (``''`` or ``max_cost``)."""
    motion_ok = (gate == '') | (gate == GATE_MAX_COST)
    end_ids, start_ids = ids
    return {(end_ids[r], start_ids[c]) for r, c in zip(rows[motion_ok], cols[motion_ok])}


def _decide(rows: np.ndarray, cols: np.ndarray, cost: np.ndarray, gate: np.ndarray,
            assigned: np.ndarray, ids: Tuple[np.ndarray, np.ndarray],
            margin: float, gated: Set[Tuple[str, str]]) -> List[Tuple[str, float, float, str, int]]:
    """
    Label each candidate pair.

    Parameters
    ----------
    rows, cols, cost, gate : np.ndarray
        Per-pair indices, costs and first failing gate.
    assigned : np.ndarray
        Mask of Hungarian-assigned pairs.
    ids : tuple of np.ndarray
        Tracklet ids of the sorted ends and of the sorted starts; used to find
        chain-reachable competitors, which do not count toward the runner-up.
    margin : float
        ``minimum_cost_margin`` on the gate model's cost scale.
    gated : set of (str, str)
        Motion-gated (end_id, start_id) pairs over all gaps up to ``max_gap``
        (``_motion_gated``); defines chain reachability.

    Returns
    -------
    list of (decision, cost, runner_up_cost, reason, n_chain_ignored)
        One entry per pair, in pair order; ``n_chain_ignored`` counts the
        chain-reachable competitors excluded from the runner-up of an
        assigned pair (0 for unassigned pairs).
    """
    motion_ok = (gate == '') | (gate == GATE_MAX_COST)
    gated_cost = np.where(motion_ok, cost, np.inf)
    end_ids, start_ids = ids
    by_row: Dict[int, List[int]] = defaultdict(list)
    by_col: Dict[int, List[int]] = defaultdict(list)
    win_row: Dict[int, float] = {}
    win_col: Dict[int, float] = {}
    for k in range(len(rows)):
        by_row[int(rows[k])].append(k)
        by_col[int(cols[k])].append(k)
        if assigned[k]:
            win_row[int(rows[k])] = win_col[int(cols[k])] = float(cost[k])
    out: List[Tuple[str, float, float, str, int]] = []
    for k in range(len(rows)):
        c = float(cost[k])
        if assigned[k]:
            ru, n_chain = _runner_up(k, rows, cols, gated_cost, by_row, by_col,
                                     (end_ids, start_ids, gated))
            note = f"; {n_chain} chain competitors ignored" if n_chain else ""
            if math.isfinite(ru) and ru - c < margin:
                out.append(('refused_margin', c, ru, f"cost {_fmt(c)} runner-up {_fmt(ru)} "
                            f"margin {_fmt(ru - c)} < {margin:g}{note}", n_chain))
            elif math.isfinite(ru):
                out.append(('linked', c, ru, f"cost {_fmt(c)} margin {_fmt(ru - c)}{note}", n_chain))
            else:
                out.append(('linked', c, math.nan, f"cost {_fmt(c)} no competitor{note}", n_chain))
        elif gate[k] == '':
            wins = [x for x in (win_row.get(int(rows[k])), win_col.get(int(cols[k])))
                    if x is not None]
            ru = min(wins) if wins else math.nan
            note = f"assignment chose cost {_fmt(ru)}" if wins else "not assigned"
            out.append(('refused_assignment', c, ru, note, 0))
        elif gate[k] == GATE_MAX_COST:
            out.append(('refused_gate', c, math.nan, GATE_MAX_COST, 0))
        else:
            out.append(('refused_gate', math.nan, math.nan, str(gate[k]), 0))
    assert len(out) == len(rows)
    return out


# ============================================================
# PUBLIC API
# ============================================================

def _stages(cfg: BridgeConfig) -> Tuple[int, ...]:
    """Upper gap bound of each linking stage.

    ``(max_gap,)`` for the linear model and for ``assignment='global'``;
    otherwise ``cfg.link_stages`` below ``max_gap``, then ``max_gap``.
    """
    if cfg.gate_model == 'linear' or cfg.assignment == 'global':
        return (int(cfg.max_gap),)
    stages = sorted({int(s) for s in cfg.link_stages if s < cfg.max_gap} | {int(cfg.max_gap)})
    assert stages[-1] == cfg.max_gap and stages[0] >= 1
    return tuple(stages)


def _excluded_label(k: int, cost: np.ndarray, gate: np.ndarray, rows: np.ndarray,
                    cols: np.ndarray, done: Tuple[Dict[int, Tuple[int, float]], ...],
                    vetoed: Tuple[Dict[int, Tuple[int, float]], ...]
                    ) -> Tuple[str, float, float, str, int]:
    """
    Label of a pair whose END or START was linked or margin-vetoed at an earlier stage.

    Parameters
    ----------
    k : int
        Pair index.
    cost, gate, rows, cols : np.ndarray
        Per-pair costs, first failing gates and end/start indices.
    done, vetoed : tuple of two dict
        ``(by end index, by start index) -> (stage, cost)`` of the earlier
        links and of the earlier ``refused_margin`` pairs.

    Returns
    -------
    tuple
        ``refused_gate`` when a gate fails; otherwise ``refused_assignment``
        with reason ``endpoint linked at stage s`` (that link's cost as the
        runner-up), or, when no endpoint was linked, ``endpoint vetoed at stage
        s`` (the vetoed pair's cost as the runner-up).
    """
    c = float(cost[k])
    if gate[k] == GATE_MAX_COST:
        return 'refused_gate', c, math.nan, GATE_MAX_COST, 0
    if gate[k] != '':
        return 'refused_gate', math.nan, math.nan, str(gate[k]), 0
    for label, (by_end, by_start) in (('linked', done), ('vetoed', vetoed)):
        earlier = [x for x in (by_end.get(int(rows[k])), by_start.get(int(cols[k])))
                   if x is not None]
        if earlier:
            stage = min(s for s, _ in earlier)
            ru = min(v for _, v in earlier)
            return 'refused_assignment', c, ru, f"endpoint {label} at stage {stage}", 0
    raise AssertionError("excluded pair must touch an endpoint linked or vetoed earlier")


def link_tracklets(ends: List[Endpoint], starts: List[Endpoint], cfg: BridgeConfig,
                   stats: Optional[Dict[str, int]] = None, *, scorer=None
                   ) -> Tuple[List[Tuple[str, str]], List[LinkDecision]]:
    """
    Link tracklet ENDs to STARTs of one video across 1..max_gap missing frames.

    Linking runs in stages of increasing gap (``_stages``): stage k assigns the
    pairs with ``stage_{k-1} < gap <= stage_k`` whose END and START are both
    still free, fixes its links, and removes the matched endpoints before
    stage k+1. An assigned pair refused by the margin veto removes its END and
    START too: the veto means "ambiguous, leave unlinked", so neither endpoint
    is retried at a later stage. Gates and costs are per pair and
    stage-independent; runner-ups are taken over the stage's own candidates,
    and chain reachability over all motion-gated pairs up to ``max_gap``
    (claw-side-vetoed pairs excluded). The linear model and
    ``cfg.assignment == 'global'`` have a single stage, so every pair is
    labelled by that stage's assignment and no reason string says "at stage".
    Each connected component's dummy diagonal is ``unmatched_cost`` or, under
    ``cfg.unmatched_cost_mode == 'adaptive'``, ``adaptive_factor`` times the
    component's largest cost (``_assign``). Under ``cfg.cost_model ==
    'learned'`` the cost is the scorer's ``-log p`` (``_pair_costs_learned``)
    and the gates, chain reachability, runner-up and margin veto work on that
    scale unchanged.

    Parameters
    ----------
    ends : list of Endpoint
        One END endpoint per tracklet (all of the same video).
    starts : list of Endpoint
        One START endpoint per tracklet (same video as ``ends``).
    cfg : BridgeConfig
        Gate model, cost model, gates, cost weights, ``link_stages``,
        ``assignment``, ``unmatched_cost_mode`` and ``adaptive_factor``. The
        max cost, unmatched cost and margin are taken from
        ``cfg.cost_thresholds()`` (the px-scale values under the linear model,
        the ``*_sqrt`` values under sqrt, ``-log`` probabilities under the
        learned cost model).
    stats : dict, optional
        Replaced in place by ``{'enumerated': n, 'pruned_by_radius': m}``:
        ``n`` pairs received an audit row, ``m`` pairs inside the time window
        were dropped for body distance ``> R_max`` (``_prune_radius``; always
        0 under linear).
    scorer : fiddler_crab.bridging.scorer.Scorer, optional
        Learned scorer for ``cfg.cost_model == 'learned'``; when None it is
        loaded with ``fiddler_crab.bridging.scorer.resolve_scorer(cfg)`` (only if the
        video has candidate pairs). Ignored under ``cost_model == 'hand'``.

    Returns
    -------
    links : list of (tracklet_a, tracklet_b)
        One-to-one accepted links, in enumeration order.
    decisions : list of LinkDecision
        One row per enumerated pair (ends sorted by (frame, tracklet_id), then
        starts by (frame, tracklet_id)); pairs beyond ``R_max`` have no row.
        ``stage`` is the 1-based stage whose gap range holds the pair. A
        gate-passing pair whose END or START was linked at an earlier stage is
        ``refused_assignment`` with reason ``endpoint linked at stage s`` and
        that link's cost as runner-up; if instead an endpoint was margin-vetoed
        at an earlier stage, the reason is ``endpoint vetoed at stage s`` and
        the runner-up is the vetoed pair's cost. A pair refused by the
        claw-side veto is ``refused_gate`` with reason ``claw_side`` and NaN
        cost. A pair that passes the motion gates and would have been vetoed
        but for an axis flip (``_axis_flip``) gets ``'; axis_flip'`` appended
        to its reason, whatever its decision. ``size_term``/``side_term`` hold
        the cue terms added to the cost (NaN under linear or with
        ``appearance_cues`` off).

    Raises
    ------
    ValueError
        If the endpoints span more than one video or a side repeats a
        tracklet_id, or the learned scorer's feature names do not match.
    """
    if ends is None or starts is None or cfg is None:
        raise ValueError("ends, starts and cfg are required")
    _check_inputs(ends, starts)
    if stats is not None:
        stats.clear()
        stats.update(enumerated=0, pruned_by_radius=0)
    if cfg.max_gap == 0 or not ends or not starts:
        return [], []
    ends = sorted(ends, key=_sort_key)
    starts = sorted(starts, key=_sort_key)
    rows, cols, n_pruned = _enumerate_pairs(ends, starts, cfg.max_gap,
                                            _prune_radius(ends, starts, cfg))
    if stats is not None:
        stats.update(enumerated=int(rows.size), pruned_by_radius=int(n_pruned))
    if rows.size == 0:
        return [], []
    scale = cfg.cost_thresholds()
    if cfg.cost_model == 'learned':
        if scorer is None:
            from fiddler_crab.bridging import scorer as scorer_mod    # lazy: loads scikit-learn
            scorer = scorer_mod.resolve_scorer(cfg)
        dt, cost, gate = _pair_costs(ends, starts, rows, cols, cfg, scorer=scorer)
    else:
        dt, cost, gate = _pair_costs(ends, starts, rows, cols, cfg)   # hand: v003 call, unchanged
    size_term, side_term, suppressed = _cue_columns(ends, starts, rows, cols, cfg)
    suppressed = suppressed & ((gate == '') | (gate == GATE_MAX_COST))   # would have been vetoed
    ids = (np.array([e.tracklet_id for e in ends], dtype=object),
           np.array([b.tracklet_id for b in starts], dtype=object))
    gated = _motion_gated(rows, cols, gate, ids)
    stages = _stages(cfg)
    stage_of = np.searchsorted(np.asarray(stages), dt - 1, side='left') + 1
    assert stage_of.min() >= 1 and stage_of.max() <= len(stages)
    labels: List[Tuple[str, float, float, str, int]] = [None] * len(rows)  # type: ignore
    done_end: Dict[int, Tuple[int, float]] = {}
    done_start: Dict[int, Tuple[int, float]] = {}
    vetoed_end: Dict[int, Tuple[int, float]] = {}
    vetoed_start: Dict[int, Tuple[int, float]] = {}
    for stage in range(1, len(stages) + 1):
        in_stage = stage_of == stage
        free = np.array([int(r) not in done_end and int(c) not in done_start
                         and int(r) not in vetoed_end and int(c) not in vetoed_start
                         for r, c in zip(rows, cols)], dtype=bool)
        for k in np.flatnonzero(in_stage & ~free):
            labels[k] = _excluded_label(int(k), cost, gate, rows, cols, (done_end, done_start),
                                        (vetoed_end, vetoed_start))
        idx = np.flatnonzero(in_stage & free)
        if idx.size == 0:
            continue
        sub_rows, sub_cols, sub_cost, sub_gate = rows[idx], cols[idx], cost[idx], gate[idx]
        assigned = _assign(sub_rows, sub_cols, sub_cost, sub_gate == '', len(ends),
                           scale['unmatched_cost'], mode=cfg.unmatched_cost_mode,
                           factor=cfg.adaptive_factor)
        sub = _decide(sub_rows, sub_cols, sub_cost, sub_gate, assigned, ids,
                      scale['minimum_cost_margin'], gated)
        for k, label in zip(idx, sub):
            labels[k] = label
            if label[0] == 'linked':
                done_end[int(rows[k])] = done_start[int(cols[k])] = (stage, float(cost[k]))
            elif label[0] == 'refused_margin':
                vetoed_end[int(rows[k])] = vetoed_start[int(cols[k])] = (stage, float(cost[k]))
    assert all(label is not None for label in labels)
    links: List[Tuple[str, str]] = []
    decisions: List[LinkDecision] = []
    for k, (decision, c, ru, reason, n_chain) in enumerate(labels):
        a, b = ends[rows[k]].tracklet_id, starts[cols[k]].tracklet_id
        if suppressed[k]:
            reason = f"{reason}; {AXIS_FLIP_NOTE}"
        decisions.append(LinkDecision(a, b, int(dt[k]) - 1, c, ru, decision, reason, int(n_chain),
                                      int(stage_of[k]), float(size_term[k]), float(side_term[k])))
        if decision == 'linked':
            links.append((a, b))
    assert len({a for a, _ in links}) == len({b for _, b in links}) == len(links)
    return links, decisions
