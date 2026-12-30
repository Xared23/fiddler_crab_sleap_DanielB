#!/usr/bin/env python3

"""
Body-first, adjacent-frame male tracklets (the v007 tracker, body_first_v001).

Copy of the sha256-pinned ``body_first_tracklets.py`` and the four pieces of
``legacy_dataset/tracklets.py`` it builds on (``Frame``, ``in_image``, the
detection ``validity`` rules and ``water_membership``), now frozen in
``legacy/scripts/``. Every statement of the algorithm is unchanged; types,
docstrings and layout are new. ``tests/tracklets/test_body_first_equivalence.py``
feeds both versions the same frames and requires identical results.

The method (docs/BODY_FIRST_TRACKLETS.md): each frame's accepted Shell
detections are joined to the previous frame's by a Hungarian assignment on a
cost that mixes body displacement, error against a damped velocity, and a
capped Shoulder-vector change. A link must also beat every alternative for
either end by ``minimum_alternative_margin``. Nothing is synthesized: a
missed frame ends the tracklet, and rejected detections keep their rows with
a reason but never get an identity.

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

# ----- numerics -----
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

# ============================================================
# CONSTANTS
# ============================================================

# Tracker parameters as read from configs/tracking/body_first_v001.yaml.
TrackerConfig = Mapping[str, Any]
BIG_COST = 1e9                  # forbidden pair in the padded assignment matrix

# ============================================================
# DETECTIONS
# ============================================================


@dataclass
class Frame:
    """The Shell (body) and Shoulder detections of one video frame."""

    index: int
    body: np.ndarray
    shoulder: np.ndarray
    body_score: np.ndarray
    shoulder_score: np.ndarray
    body_visible: np.ndarray
    shoulder_visible: np.ndarray
    observed: bool = True

    def __len__(self) -> int:
        return len(self.body)

    @classmethod
    def empty(cls, index: int, observed: bool = True) -> "Frame":
        """A frame with no detections (``observed=False``: the frame itself is missing)."""
        return cls(index, np.empty((0, 2)), np.empty((0, 2)), np.empty(0),
                   np.empty(0), np.empty(0, bool), np.empty(0, bool), observed)


def in_image(xy: np.ndarray, width: int, height: int) -> np.ndarray:
    """True for finite points inside ``[0, width) x [0, height)``."""
    return (np.isfinite(xy).all(1) & (xy[:, 0] >= 0) & (xy[:, 0] < width)
            & (xy[:, 1] >= 0) & (xy[:, 1] < height))


def base_validity(frame: Frame, width: int, height: int, config: TrackerConfig) -> Dict[str, np.ndarray]:
    """Acceptance of each detection and the reason it was rejected (``legacy_dataset`` rules).

    The first applicable reason wins: ``missing_position``, ``outside_image``,
    ``invisible``, ``low_body_score``, then ``duplicate_candidate`` (another
    finite in-image body within ``duplicate_shell_radius_px``, even a rejected
    one). Shoulder validity and body-shoulder geometry are reported alongside.
    """
    n = len(frame)
    finite = np.isfinite(frame.body).all(1)
    inside = in_image(frame.body, width, height)
    reasons = np.full(n, '', dtype=object)
    for mask, reason in [
        (~finite, 'missing_position'),
        (finite & ~inside, 'outside_image'),
        (~frame.body_visible, 'invisible'),
        (~np.isfinite(frame.body_score) | (frame.body_score < config['body_score_min']), 'low_body_score')]:
        reasons[(reasons == '') & mask] = reason
    eligible = np.flatnonzero(inside)
    duplicate = np.zeros(n, bool)
    if len(eligible) > 1:
        pairs = cKDTree(frame.body[eligible]).query_pairs(config['duplicate_shell_radius_px'], output_type='ndarray')
        if pairs.size:
            duplicate[eligible[pairs.ravel()]] = True
    reasons[(reasons == '') & duplicate] = 'duplicate_candidate'
    accepted = reasons == ''
    shoulder_valid = (in_image(frame.shoulder, width, height) & frame.shoulder_visible
                      & np.isfinite(frame.shoulder_score)
                      & (frame.shoulder_score >= config['shoulder_score_min']))
    length = np.linalg.norm(frame.shoulder - frame.body, axis=1)
    geometry_valid = (np.isfinite(length) & (length >= config['body_shoulder_length_min_px'])
                      & (length <= config['body_shoulder_length_max_px']))
    linkable = accepted & shoulder_valid & geometry_valid
    assert len(reasons) == n and accepted.dtype == bool
    return {'accepted': accepted, 'reasons': reasons, 'inside': inside,
            'duplicate': duplicate, 'shoulder_valid': shoulder_valid,
            'geometry_valid': geometry_valid, 'linkable': linkable}


def validity(frame: Frame, width: int, height: int, config: TrackerConfig) -> Dict[str, np.ndarray]:
    """``base_validity`` with every accepted body linkable (the Shoulder is optional here)."""
    result = base_validity(frame, width, height, config)
    result['linkable'] = result['accepted'].copy()
    return result

# ============================================================
# ASSOCIATION
# ============================================================


def association(previous: Frame, current: Frame, pv: Dict[str, np.ndarray], cv: Dict[str, np.ndarray],
                velocity: np.ndarray, config: TrackerConfig
                ) -> Tuple[Dict[int, int], np.ndarray, np.ndarray, Dict[int, Dict[str, Any]]]:
    """Hungarian links ``current j -> previous i``, with the margin veto.

    Returns
    -------
    Tuple
        ``links`` (current index to previous index), the incoming reason of
        every current detection, the outgoing reason of every previous one,
        and per-link details (cost, margin, step, prediction error, Shoulder use).
    """
    m, n = len(previous), len(current)
    links: Dict[int, int] = {}
    details: Dict[int, Dict[str, Any]] = {}
    incoming = np.full(n, 'no_candidate', dtype=object)
    outgoing = np.full(m, 'no_candidate', dtype=object)
    if not m or not n:
        return links, incoming, outgoing, details
    delta = current.body[None, :, :] - previous.body[:, None, :]
    distance = np.linalg.norm(delta, axis=2)
    error = np.linalg.norm(delta - velocity[:, None, :], axis=2)
    weight = config['motion_weight']
    costs = (1 - weight) * distance + weight * error
    shoulder_ok = ((pv['shoulder_valid'] & pv['geometry_valid'])[:, None]
                   & (cv['shoulder_valid'] & cv['geometry_valid'])[None, :])
    vectors = np.linalg.norm((current.shoulder - current.body)[None, :, :]
                             - (previous.shoulder - previous.body)[:, None, :], axis=2)
    costs += np.where(shoulder_ok, config['shoulder_vector_weight'] * np.minimum(
        np.nan_to_num(vectors, nan=0.0), config['shoulder_vector_cost_cap_px']), 0)
    feasible = (pv['inside'][:, None] & cv['inside'][None, :]
                & (distance <= config['max_body_displacement_px'])
                & (error <= config['max_prediction_error_px']) & np.isfinite(costs))
    # Rejected competitors keep their costs for the margin test, but are
    # never assigned an identity or used as a track's predecessor.
    all_costs = np.where(feasible, costs, np.inf)
    assignable = (feasible & pv['accepted'][:, None] & cv['accepted'][None, :]
                  & (costs <= config['max_assignment_cost']))
    rows, columns = linear_sum_assignment(_padded_costs(costs, assignable, config['unmatched_cost']))
    incoming[~cv['accepted']] = 'rejected'
    outgoing[~pv['accepted']] = 'rejected'
    for i, j in zip(rows, columns):
        if i >= m or j >= n or not assignable[i, j]:
            continue
        row, column = all_costs[i].copy(), all_costs[:, j].copy()
        row[j] = column[i] = np.inf
        margin = min(float(row.min()), float(column.min())) - float(costs[i, j])
        if margin < config['minimum_alternative_margin']:
            incoming[j] = outgoing[i] = 'ambiguous_cost_margin'
            continue
        links[int(j)] = int(i)
        incoming[j] = outgoing[i] = 'linked'
        details[int(j)] = {'cost': float(costs[i, j]),
                           'margin': None if not np.isfinite(margin) else float(margin),
                           'body_step': float(distance[i, j]),
                           'prediction_error': float(error[i, j]),
                           'shoulder_used': bool(shoulder_ok[i, j])}
    assert len(set(links.values())) == len(links), 'non-one-to-one association'
    return links, incoming, outgoing, details


def _padded_costs(costs: np.ndarray, assignable: np.ndarray, unmatched: float) -> np.ndarray:
    """Square ``(m + n)`` matrix: pair costs, then an ``unmatched`` cost for leaving either side alone."""
    m, n = costs.shape
    matrix = np.full((m + n, m + n), BIG_COST, dtype=float)
    matrix[:m, :n] = np.where(assignable, costs, BIG_COST)
    matrix[np.arange(m), n + np.arange(m)] = unmatched
    matrix[m + np.arange(n), np.arange(n)] = unmatched
    matrix[m:, n:] = 0
    assert matrix.shape == (m + n, m + n)
    return matrix

# ============================================================
# TRACKER
# ============================================================


class Tracker:
    """Streaming tracker: ``process`` each frame in order, then ``finish``."""

    def __init__(self, video_id: str, width: int, height: int, config: TrackerConfig) -> None:
        assert width > 0 and height > 0, (width, height)
        self.video_id, self.width, self.height, self.config = video_id, width, height, config
        self.prefix = f"{config['dataset_id']}/{video_id}/t"
        self.next_id = 1
        self.previous: Optional[Frame] = None
        self.pv: Optional[Dict[str, np.ndarray]] = None
        self.previous_ids: Optional[np.ndarray] = None
        self.velocity: Optional[np.ndarray] = None
        self.active: Dict[int, List[Any]] = {}       # local id -> [start, end, length, start reason]

    def name(self, local_id: int) -> str:
        """Tracklet id string for a local id."""
        return self.prefix + f'{local_id:09d}'

    def close(self, local_id: int, reason: str) -> Dict[str, Any]:
        """End an active tracklet and return its ``TRACK_SCHEMA`` row."""
        info = self.active.pop(int(local_id))
        return {'tracklet_id': self.name(int(local_id)), 'tracklet_local_id': int(local_id),
                'video_id': self.video_id, 'start_frame': info[0], 'end_frame': info[1],
                'length': info[2], 'start_reason': info[3], 'termination_reason': reason}

    def process(self, current: Frame) -> Dict[str, Any]:
        """Assign ids to one frame; returns ids, validity, reasons, predecessors and ended tracklets."""
        cv = validity(current, self.width, self.height, self.config)
        incoming = np.full(len(current), 'video_start', dtype=object)
        links: Dict[int, int] = {}
        details: Dict[int, Dict[str, Any]] = {}
        ended: List[Dict[str, Any]] = []
        if self.previous is not None:
            links, incoming, details, ended = self._link(current, cv, incoming)
        ids = np.full(len(current), -1, dtype=np.int64)
        velocity = np.zeros((len(current), 2), dtype=float)
        for j in np.flatnonzero(cv['accepted']):
            if int(j) in links:
                ids[j] = self._extend(current, links[int(j)], int(j), velocity)
            else:
                ids[j] = local_id = self.next_id
                self.next_id += 1
                self.active[local_id] = [current.index, current.index, 1, str(incoming[j])]
        self.previous, self.pv, self.previous_ids, self.velocity = current, cv, ids, velocity
        assert len(np.unique(ids[ids > 0])) == np.count_nonzero(cv['accepted'])
        return {'ids': ids, 'validity': cv, 'incoming_reason': incoming,
                'predecessor_index': np.array([links.get(j, -1) for j in range(len(current))], dtype=np.int64),
                'ended': ended, 'link_details': details}

    def _link(self, current: Frame, cv: Dict[str, np.ndarray], incoming: np.ndarray
              ) -> Tuple[Dict[int, int], np.ndarray, Dict[int, Dict[str, Any]], List[Dict[str, Any]]]:
        """Links to the previous frame, and the tracklets that end there."""
        previous, pv, previous_ids = self.previous, self.pv, self.previous_ids
        assert previous is not None and pv is not None and previous_ids is not None
        if current.index <= previous.index:
            raise ValueError('Frames must be strictly chronological')
        links: Dict[int, int] = {}
        details: Dict[int, Dict[str, Any]] = {}
        if current.index != previous.index + 1 or not current.observed or not previous.observed:
            incoming[:] = 'missing_span'
            outgoing = np.full(len(previous), 'missing_span', dtype=object)
        elif not len(current):
            outgoing = np.full(len(previous), 'empty_frame', dtype=object)
        elif not len(previous):
            incoming[:] = 'after_empty_frame'
            outgoing = np.empty(0, dtype=object)
        else:
            assert self.velocity is not None
            links, incoming, outgoing, details = association(previous, current, pv, cv, self.velocity, self.config)
        predecessors = set(links.values())
        ended = [self.close(previous_ids[i], str(outgoing[i]))
                 for i in np.flatnonzero(pv['accepted']) if int(i) not in predecessors]
        return links, incoming, details, ended

    def _extend(self, current: Frame, i: int, j: int, velocity: np.ndarray) -> int:
        """Continue the tracklet of previous detection ``i`` with current ``j``; updates ``velocity[j]``."""
        assert self.previous is not None and self.previous_ids is not None and self.velocity is not None
        local_id = int(self.previous_ids[i])
        info = self.active[local_id]
        assert info[1] + 1 == current.index
        info[1], info[2] = current.index, info[2] + 1
        a = self.config['velocity_update_weight']
        velocity[j] = (1 - a) * self.velocity[i] + a * (current.body[j] - self.previous.body[i])
        speed = np.linalg.norm(velocity[j])
        if speed > self.config['max_velocity_px_per_frame']:
            velocity[j] *= self.config['max_velocity_px_per_frame'] / speed
        return local_id

    def finish(self) -> List[Dict[str, Any]]:
        """Close every active tracklet at the end of the video."""
        result = [self.close(i, 'video_end') for i in sorted(self.active)]
        self.previous = self.pv = self.previous_ids = self.velocity = None
        assert not self.active
        return result

# ============================================================
# WATER
# ============================================================


def water_membership(xy: np.ndarray, width: int, height: int, polygon_xy: Optional[Sequence[Sequence[float]]],
                     confirmed: bool = True, uncertainty_px: float = 0) -> List[Optional[bool]]:
    """Per point: inside the water polygon (boundary included), or None when unknown.

    Unknown never defaults to land: points outside the image, an unconfirmed
    or missing polygon, and points within ``uncertainty_px`` of its boundary
    are all None.
    """
    import shapely
    from shapely.geometry import Polygon

    result: List[Optional[bool]] = [None] * len(xy)
    if not confirmed or polygon_xy is None:
        return result
    polygon = Polygon(polygon_xy)
    if not polygon.is_valid or polygon.area <= 0:
        raise ValueError('Invalid water polygon')
    indices = np.flatnonzero(in_image(xy, width, height))
    if len(indices):
        points = xy[indices]
        inside = shapely.intersects_xy(polygon, points[:, 0], points[:, 1])
        uncertain = np.zeros(len(indices), bool)
        if uncertainty_px > 0:
            uncertain = shapely.distance(shapely.points(points), polygon.boundary) <= uncertainty_px
        for i, member, unknown in zip(indices, inside, uncertain):
            result[int(i)] = None if unknown else bool(member)
    return result
