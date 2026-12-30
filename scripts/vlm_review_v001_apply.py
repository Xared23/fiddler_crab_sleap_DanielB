#!/usr/bin/env python3
"""Apply VLM review decisions (vlm_frames/review_v001/edits/*.json) -> new SLPs.

Outputs (never overwrite; human sources are only read):
  data/labels/male_vlm/danlabels.v007.vlm_revised_v001.slp       revised human male frames
  data/labels/female_vlm/female_labels.v002.vlm_revised_v001.slp revised human female frames
  data/labels/male_vlm/male_vlm_new_v001.slp     new male frames (+ the 2 pilot frames)
  data/labels/female_vlm/female_vlm_new_v001.slp new female frames
  vlm_frames/review_v001/apply_summary.json

Edit file format (one per reviewed frame, named <stem>.json):
  {"qc":         {"Q12": "delete" | {"null": [...], "set": {"Claw": [x, y]}}},
   "candidates": {"C3": "add" | {"null": [...], "set": {...}}},
   "seeds":      {"S5": "delete" | "keep" | {"null": [...], "set": {...}}},
   "added":      [{"Shell": [x, y], "Claw": [x, y], ...}],
   "notes": "..."}
Defaults: human QC items are kept unchanged; candidates are NOT added unless listed;
new-frame seeds are kept unless deleted, EXCEPT seeds that had a review tile,
which are dropped unless listed as keep/dict.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import sleap_io as sio

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vlm_review_v001 import ROOT, BASE, MAN_DIR, anchor, inst_arrays, load_preds, read_cfg  # noqa: E402

EDIT_DIR = BASE / 'edits'
OUT = {
    ('male', 'human'): ROOT / 'data/labels/male_vlm/danlabels.v007.vlm_revised_v001.slp',
    ('female', 'human'): ROOT / 'data/labels/female_vlm/female_labels.v002.vlm_revised_v001.slp',
    ('male', 'new'): ROOT / 'data/labels/male_vlm/male_vlm_new_v001.slp',
    ('female', 'new'): ROOT / 'data/labels/female_vlm/female_vlm_new_v001.slp',
}
PILOT = [ROOT / 'vlm_frames/pilot_v001/labels/male_Crab_Cam_2_2_f000192.json',
         ROOT / 'vlm_frames/pilot_v001/labels/male_Crab_Cam_2_2_f014016.json']


def modify(xy, nodes, edit):
    xy = xy.copy()
    if isinstance(edit, dict):
        for n in edit.get('null', []):
            xy[nodes.index(n)] = np.nan
        for n, p in edit.get('set', {}).items():
            xy[nodes.index(n)] = p
    return xy


def make_inst(xy, skel):
    return sio.Instance.from_numpy(np.asarray(xy, float), skeleton=skel)


def points_xy(points, nodes):
    xy = np.full((len(nodes), 2), np.nan)
    for n, p in points.items():
        if p is not None:
            xy[nodes.index(n)] = p
    return xy


def save_new(labels, target):
    assert not target.exists(), f'refusing to overwrite {target}'
    tmp = target.with_suffix('.tmp.slp')
    if tmp.exists():
        tmp.unlink()
    labels.save(str(tmp), embed=False)
    check = sio.load_slp(str(tmp), open_videos=False)
    assert len(check.labeled_frames) == len(labels.labeled_frames)
    tmp.rename(target)


def main():
    assert os.environ.get('SLURM_JOB_ID'), 'Run only inside Slurm'
    cfg = read_cfg()
    clip = str(ROOT / cfg['videos']['clip'])
    summary = []
    for sex in ('male', 'female'):
        # ------------------------------------------------ revised human frames
        src = ROOT / cfg['human'][sex]
        labels = sio.load_slp(str(src), open_videos=False)
        assert OUT[(sex, 'human')] != src
        labels.replace_filenames(new_filenames=[clip] * len(labels.videos))
        skel = labels.skeletons[0]
        nodes = list(skel.node_names)
        for lf in labels.labeled_frames:
            users = list(lf.user_instances)
            if not users:
                continue
            stem = f'{sex}_human_clip_f{lf.frame_idx:06d}'
            ef = EDIT_DIR / f'{stem}.json'
            edits = json.loads(ef.read_text()) if ef.exists() else None
            row = {'stem': stem, 'reviewed': edits is not None, 'human_before': len(users),
                   'deleted': 0, 'modified': 0, 'added': 0}
            if edits is not None:
                keep = []
                for i, inst in enumerate(users):
                    e = edits.get('qc', {}).get(f'Q{i}')
                    if e == 'delete':
                        row['deleted'] += 1
                        continue
                    if isinstance(e, dict):
                        keep.append(make_inst(modify(inst_arrays(inst, len(nodes))[0], nodes, e), skel))
                        row['modified'] += 1
                    else:
                        keep.append(inst)
                man = json.loads((MAN_DIR / f'{stem}.json').read_text())
                preds, pnodes = load_preds(ROOT / man['pred_slp'])
                assert pnodes == nodes
                plist = preds[lf.frame_idx]
                radius = 12.0 if sex == 'male' else 10.0
                anchors = [a for a in (anchor(inst_arrays(k, len(nodes))[0]) for k in keep) if a is not None]
                row['dup_skipped'] = 0
                for cid, e in edits.get('candidates', {}).items():
                    if e == 'skip':
                        continue
                    xy = modify(plist[int(cid[1:])]['xy'], nodes, e)
                    a = anchor(xy)
                    if a is not None and anchors and min(np.hypot(*(a - b)) for b in anchors) <= radius:
                        row['dup_skipped'] += 1  # candidate-candidate duplicate
                        continue
                    if a is not None:
                        anchors.append(a)
                    keep.append(make_inst(xy, skel))
                    row['added'] += 1
                    row.setdefault('added_tags', {})
                    tag = e if isinstance(e, str) else 'add'
                    row['added_tags'][tag] = row['added_tags'].get(tag, 0) + 1
                if edits.get('low'):
                    low, _ = load_preds(ROOT / man['low_slp'])
                    for lid, e in edits['low'].items():
                        if e == 'skip':
                            continue
                        xy = modify(low[lf.frame_idx][int(lid[1:])]['xy'], nodes, e)
                        a = anchor(xy)
                        if a is not None and anchors and min(np.hypot(*(a - b)) for b in anchors) <= radius:
                            row['dup_skipped'] += 1
                            continue
                        if a is not None:
                            anchors.append(a)
                        keep.append(make_inst(xy, skel))
                        row['added'] += 1
                        row['added_low'] = row.get('added_low', 0) + 1
                for pts in edits.get('added', []):
                    keep.append(make_inst(points_xy(pts, nodes), skel))
                    row['added'] += 1
                lf.instances = keep + list(lf.predicted_instances)
            row['user_after'] = len(list(lf.user_instances))
            summary.append(row)
        save_new(labels, OUT[(sex, 'human')])
        # ------------------------------------------------ new frames
        frames = []
        videos = {}
        skel_new = None
        for vk, fl in cfg['new_frames'][sex].items():
            for fr in fl:
                stem = f'{sex}_new_{vk}_f{fr:06d}'
                ef = EDIT_DIR / f'{stem}.json'
                if not ef.exists():
                    summary.append({'stem': stem, 'reviewed': False})
                    continue
                edits = json.loads(ef.read_text())
                man = json.loads((MAN_DIR / f'{stem}.json').read_text())
                pl = sio.load_slp(str(ROOT / man['pred_slp']), open_videos=False)
                skel_new = skel_new or pl.skeletons[0]
                nodes = list(skel_new.node_names)
                if vk not in videos:
                    videos[vk] = sio.Video(filename=str(ROOT / cfg['videos'][vk]), open_backend=False)
                preds, _ = load_preds(ROOT / man['pred_slp'])
                plist = preds[fr]
                insts, row = [], {'stem': stem, 'reviewed': True, 'seeds': len(plist), 'deleted': 0,
                                  'modified': 0, 'added': 0}
                tiled = {s['id'] for s in man['seeds'] if s['review_tile']}
                for p in plist:
                    sid = f'S{p["idx"]}'
                    e = edits.get('seeds', {}).get(sid)
                    if e == 'delete' or (sid in tiled and e is None):
                        row['deleted'] += 1
                        continue
                    if isinstance(e, dict):
                        row['modified'] += 1
                    insts.append(make_inst(modify(p['xy'], nodes, e), skel_new))
                if edits.get('low'):
                    low, _ = load_preds(ROOT / man['low_slp'])
                    anchors = [a for a in (anchor(inst_arrays(k, len(nodes))[0]) for k in insts) if a is not None]
                    for lid, e in edits['low'].items():
                        if e == 'skip':
                            continue
                        xy = modify(low[fr][int(lid[1:])]['xy'], nodes, e)
                        a = anchor(xy)
                        if a is not None and anchors and min(np.hypot(*(a - b)) for b in anchors) <= 10:
                            row['dup_skipped'] = row.get('dup_skipped', 0) + 1
                            continue
                        if a is not None:
                            anchors.append(a)
                        insts.append(make_inst(xy, skel_new))
                        row['added'] += 1
                        row['added_low'] = row.get('added_low', 0) + 1
                for pts in edits.get('added', []):
                    insts.append(make_inst(points_xy(pts, nodes), skel_new))
                    row['added'] += 1
                row['user_after'] = len(insts)
                frames.append(sio.LabeledFrame(video=videos[vk], frame_idx=fr, instances=insts))
                summary.append(row)
        if sex == 'male':
            skel_new = skel_new or labels.skeletons[0]
            nodes = list(skel_new.node_names)
            for pf in PILOT:
                d = json.loads(pf.read_text())
                vk = Path(d['video']).stem
                if vk not in videos:
                    videos[vk] = sio.Video(filename=d['video'], open_backend=False)
                for f in d['frames']:
                    insts = [make_inst(points_xy(i['points'], nodes), skel_new) for i in f['instances']]
                    frames.append(sio.LabeledFrame(video=videos[vk], frame_idx=f['frame_idx'], instances=insts))
                    summary.append({'stem': f'male_pilot_{vk}_f{f["frame_idx"]:06d}', 'reviewed': True,
                                    'user_after': len(insts)})
        if frames:
            new = sio.Labels(labeled_frames=frames, videos=list(videos.values()), skeletons=[skel_new])
            save_new(new, OUT[(sex, 'new')])
    (BASE / 'apply_summary.json').write_text(json.dumps(summary, indent=1))
    print('APPLY_COMPLETE', json.dumps(summary), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
