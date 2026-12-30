#!/usr/bin/env python3

"""
Male tracklets from raw v007 predictions: ``.slp`` in, observation tables out.

Copy of ``derive_tracks`` from the sha256-pinned ``prediction_finalize.py``
(frozen in ``legacy/scripts/``). From an untracked five-node prediction file
it writes, into a new folder:

- ``<video>.tracked.slp``: the same file with only the instance track
  references set (every point and score byte is checked unchanged);
- ``observations.parquet``: one row per detection, accepted or not
  (``fiddler_crab.io.schema.OBS_SCHEMA``); rejected bodies keep their rows
  with null tracklet ids;
- ``tracklets.parquet``: one row per tracklet (``TRACK_SCHEMA``);
- ``TRACKLETS_COMPLETE.json``: counts and the sha256 of the three files.

Tracking is ``fiddler_crab.tracklets.body_first``. The outputs are read back
in full before they are published. ``tests/tracklets/test_male_equivalence.py``
runs this and the frozen original on the 300-frame demo and requires the same
bytes.

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import argparse
import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

# ----- numerics -----
import numpy as np

# ----- local modules -----
from fiddler_crab.io.receipts import atomic_json, sha256
from fiddler_crab.io.schema import NODES, OBS_SCHEMA, TRACK_SCHEMA
from fiddler_crab.tracklets.body_first import Frame, Tracker, TrackerConfig, water_membership

# ============================================================
# CONSTANTS
# ============================================================

WRITE_EVERY = 40                # frames per parquet row group
READ_BLOCK = 100000             # rows per comparison block when checking raw bytes

# ============================================================
# READ-BACK
# ============================================================


def readback_slp(path: Path, total_frames: int, expected_tracks: Optional[int] = None) -> int:
    """Frame count, skeleton and track count of an SLP, with representative frames materialized."""
    import sleap_io as sio

    labels = sio.load_slp(path, open_videos=False, lazy=True)
    assert len(labels) == total_frames
    assert labels.skeletons[0].node_names == NODES
    if expected_tracks is not None:
        assert len(labels.tracks) == expected_tracks
    for index in sorted(set([0, min(39, total_frames - 1), min(40, total_frames - 1), total_frames - 1])):
        assert labels[index].frame_idx == index
    return len(labels.tracks)

# ============================================================
# TRACKING PASS
# ============================================================


def frame_detections(raw: Any, frame_index: int, row: Any) -> tuple:
    """The instances, points and ``Frame`` of one SLP frame row."""
    assert int(row['frame_idx']) == frame_index
    lo, hi = int(row['instance_id_start']), int(row['instance_id_end'])
    instances = raw['instances'][lo:hi]
    if len(instances):
        points = raw['pred_points'][int(instances['point_id_start'][0]):int(instances['point_id_end'][-1])].reshape(-1, 5)
    else:
        points = np.empty((0, 5), dtype=raw['pred_points'].dtype)
    xy = np.stack([points['x'], points['y']], axis=-1)
    frame = Frame(frame_index, xy[:, 0], xy[:, 1], points['score'][:, 0], points['score'][:, 1],
                  points['visible'][:, 0], points['visible'][:, 1])
    return lo, instances, points, frame


def observation_records(video_id: str, tracker: Tracker, frame: Frame, lo: int, instances: Any,
                        points: Any, result: Dict[str, Any], water: Sequence[Optional[bool]]) -> List[Dict]:
    """``OBS_SCHEMA`` rows for every detection of one frame, accepted or not."""
    rows = []
    for j, local_id in enumerate(result['ids']):
        assigned = int(local_id) > 0
        record = {'video_id': video_id, 'frame': frame.index, 'instance_index': j,
                  'raw_instance_id': lo + j, 'detection_id': f'{video_id}/f{frame.index:06d}/i{j:04d}',
                  'tracklet_id': tracker.name(int(local_id)) if assigned else None,
                  'tracklet_local_id': int(local_id) if assigned else None,
                  'accepted_for_tracking': assigned,
                  'rejection_reason': str(result['validity']['reasons'][j]) or None,
                  'incoming_reason': str(result['incoming_reason'][j]), 'instance_score': float(instances['score'][j]),
                  'body_x': float(frame.body[j, 0]), 'body_y': float(frame.body[j, 1]),
                  'body_score': float(frame.body_score[j]), 'centroid_source': 'shell_proxy', 'water': water[j]}
        for k, node in enumerate(NODES):
            for field in ('x', 'y', 'score', 'visible'):
                value = points[field][j, k]
                record[f'{node.lower()}_{field}'] = bool(value) if field == 'visible' else float(value)
        rows.append(record)
    assert len(rows) == len(frame)
    return rows


def track_file(raw_path: Path, tmp: Path, obs_path: Path, tracks_path: Path, video_id: str,
               width: int, height: int, config: TrackerConfig,
               polygon: Optional[Sequence[Sequence[float]]]) -> Dict[str, int]:
    """Track every frame of ``raw_path``; write the tracked SLP copy ``tmp`` and both parquets."""
    import h5py
    import pyarrow as pa
    import pyarrow.parquet as pq

    tracker = Tracker(video_id, width, height, config)
    count = accepted = track_count = 0
    obs_buffer: List[Dict] = []
    track_buffer: List[Dict] = []
    with h5py.File(raw_path, 'r') as raw, h5py.File(tmp, 'r+') as tracked, \
         pq.ParquetWriter(obs_path, OBS_SCHEMA, compression='zstd') as obs_writer, \
         pq.ParquetWriter(tracks_path, TRACK_SCHEMA, compression='zstd') as track_writer:
        del tracked['tracks_json']
        catalog = tracked.create_dataset('tracks_json', shape=(0,), maxshape=(None,), dtype=h5py.string_dtype('utf-8'))
        frames = raw['frames'][:]
        for frame_index, row in enumerate(frames):
            lo, instances, points, frame = frame_detections(raw, frame_index, row)
            result = tracker.process(frame)
            ids = result['ids']
            assert len(set(ids[ids > 0])) == int((ids > 0).sum())
            track_buffer.extend(result['ended'])
            water = water_membership(frame.body, width, height, polygon) if polygon is not None else [None] * len(frame)
            obs_buffer.extend(observation_records(video_id, tracker, frame, lo, instances, points, result, water))
            # Only the track-reference field changes. Scores and every raw node survive.
            instances['track'] = np.where(ids > 0, ids - 1, -1)
            tracked['instances'][lo:lo + len(instances)] = instances
            new_count = tracker.next_id - 1
            if new_count > track_count:
                catalog.resize((new_count,))
                catalog[track_count:new_count] = [json.dumps([tracker.active[i][0], tracker.name(i)])
                                                  for i in range(track_count + 1, new_count + 1)]
                track_count = new_count
            count += len(ids)
            accepted += int((ids > 0).sum())
            if (frame_index + 1) % WRITE_EVERY == 0:
                obs_writer.write_table(pa.Table.from_pylist(obs_buffer, schema=OBS_SCHEMA))
                track_writer.write_table(pa.Table.from_pylist(track_buffer, schema=TRACK_SCHEMA))
                obs_buffer.clear()
                track_buffer.clear()
        track_buffer.extend(tracker.finish())
        obs_writer.write_table(pa.Table.from_pylist(obs_buffer, schema=OBS_SCHEMA))
        track_writer.write_table(pa.Table.from_pylist(track_buffer, schema=TRACK_SCHEMA))
        tracked.attrs['identity_status'] = 'experimental_not_ground_truth_validated'
        tracked.attrs['raw_predictions_sha256'] = sha256(raw_path)
        tracked.flush()
    return {'observations': count, 'accepted': accepted, 'tracklets': track_count, 'frames': len(frames)}

# ============================================================
# VERIFICATION
# ============================================================


def check_raw_unchanged(raw_path: Path, tmp: Path, track_count: int) -> np.ndarray:
    """Every raw byte except the track field is unchanged; returns the written track references."""
    import h5py

    with h5py.File(raw_path, 'r') as raw, h5py.File(tmp, 'r') as tracked:
        for key in ('frames', 'pred_points', 'points'):
            assert raw[key].shape == tracked[key].shape
            for start in range(0, len(raw[key]), READ_BLOCK):
                assert raw[key][start:start + READ_BLOCK].tobytes() == tracked[key][start:start + READ_BLOCK].tobytes()
        for start in range(0, len(raw['instances']), READ_BLOCK):
            a, b = raw['instances'][start:start + READ_BLOCK], tracked['instances'][start:start + READ_BLOCK]
            assert np.all((b['track'] >= -1) & (b['track'] < track_count)) if track_count else np.all(b['track'] == -1)
            b['track'] = a['track']
            assert a.tobytes() == b.tobytes()
        expected_ids = tracked['instances']['track'][:]
    assert expected_ids.ndim == 1
    return expected_ids


def check_parquets(obs_path: Path, tracks_path: Path, expected_ids: np.ndarray, counts: Dict[str, int]) -> None:
    """Row order, id correspondence with the SLP, and tracklet lengths, read back in full."""
    import pyarrow.parquet as pq

    track_count = counts['tracklets']
    offset = 0
    lengths = np.zeros(track_count, np.int64)
    last_frames = np.full(track_count, -1, np.int64)
    for batch in pq.ParquetFile(obs_path).iter_batches(batch_size=10000):
        for row in batch.to_pylist():
            tid = row['tracklet_local_id']
            assert row['raw_instance_id'] == offset
            assert expected_ids[offset] == (-1 if tid is None else tid - 1)
            if tid is not None:
                k = tid - 1
                assert last_frames[k] == -1 or last_frames[k] + 1 == row['frame']
                last_frames[k] = row['frame']
                lengths[k] += 1
            offset += 1
    assert offset == counts['observations'] and int(lengths.sum()) == counts['accepted']
    seen = set()
    for batch in pq.ParquetFile(tracks_path).iter_batches():
        for row in batch.to_pylist():
            k = row['tracklet_local_id'] - 1
            assert k not in seen and row['length'] == lengths[k]
            assert row['end_frame'] - row['start_frame'] + 1 == row['length']
            seen.add(k)
    assert len(seen) == track_count

# ============================================================
# STAGE
# ============================================================


def derive_tracks(raw_path: Path, output_directory: Path, video_id: str, config: TrackerConfig,
                  width: int, height: int, polygon: Optional[Sequence[Sequence[float]]] = None) -> Dict[str, Any]:
    """Track one raw prediction file into a new folder (see module docstring).

    Parameters
    ----------
    raw_path : Path
        Untracked five-node ``.predictions.slp``.
    output_directory : Path
        Created here; refused if it exists.
    video_id : str
        Video name used in detection and tracklet ids.
    config : TrackerConfig
        ``configs/tracking/body_first_v001.yaml`` contents (``dataset_id`` names the run).
    width, height : int
        Native image size in pixels.
    polygon : sequence of (x, y), optional
        Water region; without it the ``water`` column is null.

    Returns
    -------
    Dict[str, Any]
        The ``TRACKLETS_COMPLETE.json`` contents.
    """
    directory = Path(output_directory)
    directory.mkdir(exist_ok=False)
    target = directory / f'{video_id}.tracked.slp'
    tmp = target.with_suffix('.tmp.slp')
    shutil.copyfile(raw_path, tmp)
    obs_path, tracks_path = directory / 'observations.tmp.parquet', directory / 'tracklets.tmp.parquet'
    counts = track_file(Path(raw_path), tmp, obs_path, tracks_path, video_id, width, height, config, polygon)
    expected_ids = check_raw_unchanged(Path(raw_path), tmp, counts['tracklets'])
    check_parquets(obs_path, tracks_path, expected_ids, counts)
    readback_slp(tmp, counts['frames'], counts['tracklets'])
    tmp.rename(target)
    obs_final, tracks_final = directory / 'observations.parquet', directory / 'tracklets.parquet'
    obs_path.rename(obs_final)
    tracks_path.rename(tracks_final)
    summary = {'observations': counts['observations'], 'accepted_for_tracking': counts['accepted'],
               'unassigned_observations': counts['observations'] - counts['accepted'],
               'tracklets': counts['tracklets'],
               'raw_measurements_unchanged': True, 'parquet_readback_passed': True,
               'scientific_identity_accuracy': 'not_ground_truth_validated',
               'files': {p.name: sha256(p) for p in (target, obs_final, tracks_final)}}
    atomic_json(directory / 'TRACKLETS_COMPLETE.json', summary)
    return summary

# ============================================================
# __main__
# ============================================================


if __name__ == "__main__":

    from fiddler_crab.paths import PROJECT_ROOT

    parser = argparse.ArgumentParser(prog="crab tracklets male", description=__doc__.split("\n\n")[0])

    # ----- required -----
    parser.add_argument("--predictions", type=Path, required=True, help="untracked .predictions.slp")
    parser.add_argument("--out", type=Path, required=True, help="output folder (must not exist)")
    parser.add_argument("--width", type=int, required=True, help="native image width, px")
    parser.add_argument("--height", type=int, required=True, help="native image height, px")

    # ----- optional -----
    parser.add_argument("--video-id", default=None, help="default: the file name before the first dot")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/tracking/body_first_v001.yaml")
    parser.add_argument("--dataset-id", default=None, help="run name in tracklet ids (default: the config's)")
    parser.add_argument("--water-regions", type=Path, default=None,
                        help="JSON with videos.<video_id>.polygon_xy; without it `water` is null")

    args = parser.parse_args()

    # =========================================================
    # CONFIGURE
    # =========================================================
    import yaml

    video_id = args.video_id or args.predictions.name.split(".")[0]
    config = yaml.safe_load(args.config.read_text())
    if args.dataset_id:
        config["dataset_id"] = args.dataset_id
    polygon = None
    if args.water_regions is not None:
        polygon = json.loads(args.water_regions.read_text())["videos"][video_id]["polygon_xy"]

    # =========================================================
    # TRACK
    # =========================================================
    summary = derive_tracks(args.predictions, args.out, video_id, config, args.width, args.height, polygon)
    print(json.dumps(summary, indent=1), flush=True)
