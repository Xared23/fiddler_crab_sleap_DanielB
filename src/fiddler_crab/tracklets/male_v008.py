#!/usr/bin/env python3

"""
Body-first male tracklets from v008 prediction chunks (`crab tracklets male-v008`).

The v008 male model (five nodes, same names and order as v007) writes
40-frame ``.npz`` chunks rather than a ``.predictions.slp``
(``fiddler_crab.predict.v008``). This module feeds a window of those chunks
to the unchanged body-first ``Tracker`` with ``body_first_v001`` parameters
and writes the same two tables ``crab tracklets male`` writes:

- ``observations.parquet`` (``OBS_SCHEMA``): every detection, accepted or not.
  ``raw_instance_id`` is the row in the window's concatenated chunk arrays;
  a node is ``visible`` when its coordinates are finite.
- ``tracklets.parquet`` (``TRACK_SCHEMA``).
- ``TRACKLETS_COMPLETE.json``: counts, inputs and output sha256.

There is no tracked ``.slp`` copy: there is no raw ``.slp`` to copy. The
tracker parameters were chosen on v007 predictions; on v008 they are
untested beyond the continuity checks below.

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import argparse
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

# ----- numerics -----
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

# ----- local modules -----
from fiddler_crab.io.receipts import atomic_json, sha256
from fiddler_crab.io.schema import NODES, OBS_SCHEMA, TRACK_SCHEMA
from fiddler_crab.predict.v008 import NODES as V008_NODES
from fiddler_crab.predict.v008 import chunk_starts, load_chunks
from fiddler_crab.tracklets.body_first import Frame, Tracker, TrackerConfig, water_membership
from fiddler_crab.tracklets.male import WRITE_EVERY, check_parquets, observation_records

# ============================================================
# CONSTANTS
# ============================================================

POINT_DTYPE = np.dtype([("x", "f8"), ("y", "f8"), ("score", "f8"), ("visible", "?")])
INSTANCE_DTYPE = np.dtype([("score", "f8")])
assert V008_NODES["male"] == NODES, "v008 male nodes differ from the observation schema's"

# ============================================================
# CHUNKS -> FRAMES
# ============================================================


def structured(arr: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """The chunk arrays as SLP-like ``instances`` (score) and ``points`` (x, y, score, visible per node)."""
    kp, scores = arr["kp"].astype(np.float64), arr["kp_scores"].astype(np.float64)
    assert kp.shape[1:] == (len(NODES), 2) and scores.shape == kp.shape[:2], (kp.shape, scores.shape)
    points = np.empty(kp.shape[:2], dtype=POINT_DTYPE)
    points["x"], points["y"], points["score"] = kp[..., 0], kp[..., 1], scores
    points["visible"] = np.isfinite(kp).all(axis=-1)
    instances = np.empty(len(kp), dtype=INSTANCE_DTYPE)
    instances["score"] = arr["instance_score"].astype(np.float64)
    assert len(instances) == len(points) == len(arr["frame"])
    return instances, points


def window_frames(frames: np.ndarray, start: int, stop: int) -> Iterator[Tuple[int, int, int]]:
    """``(frame, lo, hi)`` for every frame of ``[start, stop)``; rows ``lo:hi`` are that frame's detections."""
    assert start < stop, (start, stop)
    assert np.all(np.diff(frames) >= 0), "chunk rows are not in frame order"
    bounds = np.searchsorted(frames, np.arange(start, stop + 1), side="left")
    for k, index in enumerate(range(start, stop)):
        yield index, int(bounds[k]), int(bounds[k + 1])


def frame_of(index: int, points: np.ndarray) -> Frame:
    """The tracker's ``Frame`` (Shell body, Shoulder) for one frame's ``points`` rows."""
    shell, shoulder = NODES.index("Shell"), NODES.index("Shoulder")
    xy = np.stack([points["x"], points["y"]], axis=-1)
    frame = Frame(index, xy[:, shell], xy[:, shoulder], points["score"][:, shell], points["score"][:, shoulder],
                  points["visible"][:, shell], points["visible"][:, shoulder])
    assert frame.body.shape == (len(points), 2) and len(frame) == len(points)
    return frame

# ============================================================
# TRACKING PASS
# ============================================================


def track_window(arr: Dict[str, np.ndarray], start: int, stop: int, obs_path: Path, tracks_path: Path,
                 video_id: str, width: int, height: int, config: TrackerConfig,
                 polygon: Optional[Sequence[Sequence[float]]] = None) -> Tuple[Dict[str, int], np.ndarray]:
    """Track ``[start, stop)`` of the chunk arrays and write both parquets.

    Returns the counts and, per chunk row, the zero-based track reference the
    tracker gave it (-1: unassigned), for ``check_parquets``.
    """
    instances, points = structured(arr)
    tracker = Tracker(video_id, width, height, config)
    refs = np.full(len(instances), -2, dtype=np.int64)
    count = accepted = 0
    obs_buffer: List[Dict] = []
    track_buffer: List[Dict[str, Any]] = []
    with pq.ParquetWriter(obs_path, OBS_SCHEMA, compression="zstd") as obs_writer, \
         pq.ParquetWriter(tracks_path, TRACK_SCHEMA, compression="zstd") as track_writer:
        for n, (index, lo, hi) in enumerate(window_frames(arr["frame"], start, stop)):
            frame = frame_of(index, points[lo:hi])
            result = tracker.process(frame)
            track_buffer.extend(result["ended"])
            refs[lo:hi] = np.where(result["ids"] > 0, result["ids"] - 1, -1)
            water = (water_membership(frame.body, width, height, polygon) if polygon is not None
                     else [None] * len(frame))
            obs_buffer.extend(observation_records(video_id, tracker, frame, lo, instances[lo:hi],
                                                  points[lo:hi], result, water))
            count += len(frame)
            accepted += int((result["ids"] > 0).sum())
            if (n + 1) % WRITE_EVERY == 0:
                obs_writer.write_table(pa.Table.from_pylist(obs_buffer, schema=OBS_SCHEMA))
                track_writer.write_table(pa.Table.from_pylist(track_buffer, schema=TRACK_SCHEMA))
                obs_buffer.clear()
                track_buffer.clear()
        track_buffer.extend(tracker.finish())
        obs_writer.write_table(pa.Table.from_pylist(obs_buffer, schema=OBS_SCHEMA))
        track_writer.write_table(pa.Table.from_pylist(track_buffer, schema=TRACK_SCHEMA))
    assert count == len(arr["frame"]), f"tracked {count} of {len(arr['frame'])} detections"
    assert (refs >= -1).all(), "a chunk row was never tracked"
    counts = {"observations": count, "accepted": accepted, "tracklets": tracker.next_id - 1, "frames": stop - start}
    return counts, refs


def derive_tracks_v008(chunks: Path, start: int, stop: int, output_directory: Path, video_id: str,
                       config: TrackerConfig, width: int, height: int,
                       polygon: Optional[Sequence[Sequence[float]]] = None) -> Dict[str, Any]:
    """Track one window of v008 male chunks into a new folder (see module docstring).

    Parameters
    ----------
    chunks : Path
        Folder of ``<start>.npz`` male chunks covering ``[start, stop)``.
    start, stop : int
        Half-open frame window, on 40-frame chunk boundaries.
    output_directory : Path
        Created here; refused if it exists.
    video_id, config, width, height, polygon
        As for ``fiddler_crab.tracklets.male.derive_tracks``.

    Returns
    -------
    Dict[str, Any]
        The ``TRACKLETS_COMPLETE.json`` contents.
    """
    arr = load_chunks(Path(chunks), start, stop)
    assert arr["kp"].shape[1:] == (len(NODES), 2), f"{chunks}: not five-node male chunks"
    directory = Path(output_directory)
    directory.mkdir(exist_ok=False)
    obs_tmp, tracks_tmp = directory / "observations.tmp.parquet", directory / "tracklets.tmp.parquet"
    counts, refs = track_window(arr, start, stop, obs_tmp, tracks_tmp, video_id, width, height, config, polygon)
    check_parquets(obs_tmp, tracks_tmp, refs, counts)
    obs_final, tracks_final = directory / "observations.parquet", directory / "tracklets.parquet"
    obs_tmp.rename(obs_final)
    tracks_tmp.rename(tracks_final)
    summary = {"source": "v008_chunks", "frames": [start, stop],
               "chunks": {f"{s:06d}.npz": sha256(Path(chunks) / f"{s:06d}.npz") for s in chunk_starts(start, stop)},
               "observations": counts["observations"], "accepted_for_tracking": counts["accepted"],
               "unassigned_observations": counts["observations"] - counts["accepted"],
               "tracklets": counts["tracklets"], "parquet_readback_passed": True,
               "scientific_identity_accuracy": "not_ground_truth_validated",
               "files": {p.name: sha256(p) for p in (obs_final, tracks_final)}}
    atomic_json(directory / "TRACKLETS_COMPLETE.json", summary)
    return summary

# ============================================================
# __main__
# ============================================================


if __name__ == "__main__":

    import json

    import yaml

    from fiddler_crab.paths import PROJECT_ROOT

    parser = argparse.ArgumentParser(prog="crab tracklets male-v008", description=__doc__.split("\n\n")[0])

    # ----- required -----
    parser.add_argument("--chunks", type=Path, required=True, help="folder of v008 male <start>.npz chunks")
    parser.add_argument("--start", type=int, required=True, help="first frame (inclusive)")
    parser.add_argument("--stop", type=int, required=True, help="last frame (exclusive)")
    parser.add_argument("--out", type=Path, required=True, help="output folder (must not exist)")
    parser.add_argument("--width", type=int, required=True, help="native image width, px")
    parser.add_argument("--height", type=int, required=True, help="native image height, px")
    parser.add_argument("--video-id", required=True, help="video name used in detection and tracklet ids")

    # ----- optional -----
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/tracking/body_first_v001.yaml")
    parser.add_argument("--dataset-id", default=None, help="run name in tracklet ids (default: the config's)")
    parser.add_argument("--water-regions", type=Path, default=None,
                        help="JSON with videos.<video_id>.polygon_xy; without it `water` is null")

    args = parser.parse_args()

    # =========================================================
    # CONFIGURE AND TRACK
    # =========================================================
    tracker_config = dict(yaml.safe_load(args.config.read_text()))
    if args.dataset_id:
        tracker_config["dataset_id"] = args.dataset_id
    water_polygon = None
    if args.water_regions is not None:
        water_polygon = json.loads(args.water_regions.read_text())["videos"][args.video_id]["polygon_xy"]
    result = derive_tracks_v008(args.chunks, args.start, args.stop, args.out, args.video_id, tracker_config,
                                args.width, args.height, water_polygon)
    print(json.dumps({k: result[k] for k in ("observations", "accepted_for_tracking", "tracklets")}), flush=True)
