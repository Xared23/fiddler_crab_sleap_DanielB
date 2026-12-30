#!/usr/bin/env python3
"""Load the v008 male + female predictions into ONE pandas DataFrame.

Usage (inside the project .venv, e.g. in a Slurm job):
    from load_dataframe import load_dataframe
    df = load_dataframe('/path/to/outputs_v008_YYMMDD_HHMM')            # fast (parquet)
    df = load_dataframe('/path/to/outputs_v008_YYMMDD_HHMM', source='slp')  # from the .slp files

or:  python load_dataframe.py OUTPUT_DIR [--source slp] [--out all.parquet]

One row per detection. Columns: video, frame, sex, track_id (None = not
assigned to a tracklet), instance_score, centroid_x/y/score, and <node>_x/_y/_score
for every node (male: Shell, Shoulder, Elbow, Claw, Arm; female: FBody).
Node columns that do not apply to a sex are NaN. Coordinates are native video pixels.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def _from_slp(pose_path: Path, centroid_path: Path, sex: str) -> pd.DataFrame:
    import sleap_io as sio
    pose = sio.load_slp(str(pose_path), open_videos=False)
    cen = sio.load_slp(str(centroid_path), open_videos=False)
    nodes = list(pose.skeletons[0].node_names)
    video = Path(pose.videos[0].filename).stem
    cmap = {lf.frame_idx: lf for lf in cen.labeled_frames}
    rows = []
    for lf in pose.labeled_frames:
        clf = cmap.get(lf.frame_idx)
        cins = list(clf.instances) if clf is not None else []
        for k, inst in enumerate(lf.instances):
            pts = inst.points
            xy = np.array(pts['xy'], dtype=float)
            sc = np.array(pts['score'], dtype=float)
            row = {'video': video, 'frame': int(lf.frame_idx), 'sex': sex,
                   'track_id': inst.track.name if inst.track is not None else None,
                   'instance_score': float(inst.score)}
            if k < len(cins):  # centroid file stores the same detections in the same order
                c = cins[k]
                row.update(centroid_x=float(c.points['xy'][0][0]), centroid_y=float(c.points['xy'][0][1]),
                           centroid_score=float(c.score))
            for i, nd in enumerate(nodes):
                row[f'{nd}_x'], row[f'{nd}_y'], row[f'{nd}_score'] = xy[i, 0], xy[i, 1], sc[i]
            rows.append(row)
    return pd.DataFrame(rows)


def load_dataframe(output_dir, source: str = 'parquet') -> pd.DataFrame:
    output_dir = Path(output_dir)
    frames = []
    for sex in ('male', 'female'):
        d = output_dir / sex
        if not d.is_dir():
            continue
        if source == 'parquet':
            for f in sorted(d.glob('*.observations.parquet')):
                frames.append(pd.read_parquet(f))
        elif source == 'slp':
            for pose in sorted(d.glob('*.pose.slp')):
                cen = pose.with_name(pose.name.replace('.pose.slp', '.centroid.slp'))
                frames.append(_from_slp(pose, cen, sex))
        else:
            raise ValueError(source)
    if not frames:
        raise FileNotFoundError(f'no {source} outputs under {output_dir}')
    df = pd.concat(frames, ignore_index=True, sort=False)
    df['track_id'] = df['track_id'].astype('string')
    first = ['video', 'frame', 'sex', 'track_id', 'instance_score', 'centroid_x', 'centroid_y', 'centroid_score']
    return df[[c for c in first if c in df.columns] + [c for c in df.columns if c not in first]]


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('output_dir')
    ap.add_argument('--source', default='parquet', choices=['parquet', 'slp'])
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    df = load_dataframe(a.output_dir, a.source)
    print(df.head())
    print(len(df), 'rows')
    if a.out:
        df.to_parquet(a.out, index=False)
