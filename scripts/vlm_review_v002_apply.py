#!/usr/bin/env python3
"""VLM review v002 apply (GPU): v001 label files + v002 decisions -> new files.

Decisions: vlm_frames/review_v002/edits/<stem>.json
  {"delete": ["V12", ...],                 # VLM-originated instances to drop
   "null":   {"V5": ["Claw", "Arm"]},      # nodes to clear
   "low":    {"L3": "add" | {"null": [...]}},   # male 0.01 detections to add
   "marks":  [[x, y], ...],                # Shell marks of missed males: pose from
                                           # the centered-instance model (GT centroid)
   "points": [{"Shell": [x, y], ...}],     # fully manual instances
   "notes": "..."}
Human-labelled instances (index < first_vlm_index) are never touched.
Output version comes from vlm_frames/review_v002/apply_config.json ("out_version");
existing outputs are never overwritten. Also renders verification sheets of every
instance added in this step (`added_<stem>_NN.jpg`, IDs A<k>).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import sleap_io as sio

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vlm_review_v001 import (ROOT, MALE_EDGES, anchor, draw_pose, inst_arrays, load_preds,  # noqa: E402
                             log, make_tile, read_cfg, save_sheets, to_bgr)
import vlm_review_v001 as v1  # noqa: E402
from vlm_review_v002 import BASE, MAN_DIR, SHEET_DIR, V001, vkey  # noqa: E402

EDIT_DIR = BASE / 'edits'
POSE_DIR = BASE / 'posing'


def modify(xy, nodes, e):
    xy = xy.copy()
    if isinstance(e, dict):
        for n in e.get('null', []):
            xy[nodes.index(n)] = np.nan
        for n, p in e.get('set', {}).items():
            xy[nodes.index(n)] = p
    return xy


def pose_marks(cfg, marks, skel, video_paths):
    """marks: {(vk, fr): [[x, y], ...]} -> {(vk, fr): [xy (n,2)]} using GT-centroid
    top-down inference with the male centered-instance model only."""
    nodes = list(skel.node_names)
    out = {}
    if not marks:
        return out, 'no marks'
    POSE_DIR.mkdir(parents=True, exist_ok=True)
    try:
        import torch
        from sleap_nn.inference.predictor import Predictor
        predictor = Predictor.from_model_paths([str(ROOT / cfg['models']['male'][1])], device='cuda',
                                               batch_size=1, peak_threshold=.2, max_instances=None,
                                               tracker_config=None, filter_config=None)
        for vk in sorted({k[0] for k in marks}):
            video = sio.Video(filename=str(video_paths[vk]), open_backend=False)
            frames = []
            for (v, fr), pts in sorted(marks.items()):
                if v != vk:
                    continue
                insts = []
                for p in pts:
                    xy = np.full((len(nodes), 2), np.nan)
                    xy[0] = p
                    insts.append(sio.Instance.from_numpy(xy, skeleton=skel))
                frames.append(sio.LabeledFrame(video=video, frame_idx=fr, instances=insts))
            src = POSE_DIR / f'marks_{vk}.slp'
            if src.exists():
                src.unlink()
            sio.Labels(labeled_frames=frames, videos=[video], skeletons=[skel]).save(str(src), embed=False)
            res = predictor.predict(str(src), make_labels=True, clean_empty_frames=False,
                                    max_instances=None, return_confmaps=False, return_crops=False)
            res.save(str(POSE_DIR / f'posed_{vk}.slp'), embed=False)
            got = {}
            for lf in res.labeled_frames:
                got.setdefault(int(lf.frame_idx), []).extend(
                    inst_arrays(i, len(nodes))[0] for i in lf.predicted_instances)
            for (v, fr), pts in marks.items():
                if v != vk:
                    continue
                for p in pts:
                    p = np.asarray(p, float)
                    best, bd = None, 1e9
                    for xy in got.get(fr, []):
                        a = anchor(xy)
                        if a is not None and np.hypot(*(a - p)) < bd:
                            best, bd = xy, np.hypot(*(a - p))
                    if best is not None and bd <= 12:
                        xy = best.copy()
                    else:
                        xy = np.full((len(nodes), 2), np.nan)
                        xy[0] = p
                    out.setdefault((v, fr), []).append(xy)
        del predictor
        torch.cuda.empty_cache()
        return out, 'ok'
    except Exception as exc:  # fall back to Shell-only instances
        log('POSE_FAILED', repr(exc))
        for k, pts in marks.items():
            for p in pts:
                xy = np.full((len(nodes), 2), np.nan)
                xy[0] = p
                out.setdefault(k, []).append(xy)
        return out, f'failed: {exc!r}'


def main():
    assert os.environ.get('SLURM_JOB_ID'), 'Run only inside Slurm'
    cfg = read_cfg()
    ver = json.loads((BASE / 'apply_config.json').read_text())['out_version']
    video_paths = {k: ROOT / v for k, v in cfg['videos'].items()}
    summary, added_for_render = [], []
    for (sex, kind), src in V001.items():
        labels = sio.load_slp(str(src), open_videos=False)
        skel = labels.skeletons[0]
        nodes = list(skel.node_names)
        target = Path(str(src).replace('_v001.slp', f'_{ver}.slp'))
        if ver.startswith('test'):
            (BASE / ver).mkdir(parents=True, exist_ok=True)
            target = BASE / ver / target.name
        assert target != src and not target.exists(), target
        edits = {}
        marks = {}
        for lf in labels.labeled_frames:
            vk, fr = vkey(lf.video.filename), int(lf.frame_idx)
            stem = f'{sex}_{kind}_{vk}_f{fr:06d}'
            ef = EDIT_DIR / f'{stem}.json'
            if ef.exists():
                edits[(vk, fr)] = (stem, json.loads(ef.read_text()))
                if edits[(vk, fr)][1].get('marks'):
                    marks[(vk, fr)] = edits[(vk, fr)][1]['marks']
        posed, pose_status = pose_marks(cfg, marks, skel, video_paths) if sex == 'male' else ({}, 'n/a')
        log('POSE', sex, kind, pose_status)
        for lf in labels.labeled_frames:
            vk, fr = vkey(lf.video.filename), int(lf.frame_idx)
            if (vk, fr) not in edits:
                continue
            stem, e = edits[(vk, fr)]
            man = json.loads((MAN_DIR / f'{stem}.json').read_text())
            first = man['first_vlm_index']
            users = list(lf.user_instances)
            row = {'stem': stem, 'before': len(users), 'deleted': 0, 'modified': 0, 'added_low': 0,
                   'added_marks': 0, 'added_points': 0}
            keep = []
            for i, inst in enumerate(users):
                vid = f'V{i}'
                if i >= first and vid in e.get('delete', []):
                    row['deleted'] += 1
                    continue
                if i >= first and e.get('delete_near'):
                    a = anchor(inst_arrays(inst, len(nodes))[0])
                    if a is not None and any(np.hypot(a[0] - x, a[1] - y) <= r for x, y, r in e['delete_near']):
                        row['deleted'] += 1
                        continue
                if i >= first and vid in e.get('null', {}):
                    xy = modify(inst_arrays(inst, len(nodes))[0], nodes, {'null': e['null'][vid]})
                    keep.append(sio.Instance.from_numpy(xy, skeleton=skel))
                    row['modified'] += 1
                else:
                    keep.append(inst)
            new = []
            if e.get('low'):
                low, _ = load_preds(ROOT / man['low_slp'])
                for lid, d in e['low'].items():
                    if d == 'skip':
                        continue
                    new.append(modify(low[fr][int(lid[1:])]['xy'], nodes, d))
                    row['added_low'] += 1
            for xy in posed.get((vk, fr), []):
                new.append(xy)
                row['added_marks'] += 1
            for pts in e.get('points', []):
                xy = np.full((len(nodes), 2), np.nan)
                for n, p in pts.items():
                    if p is not None:
                        xy[nodes.index(n)] = p
                new.append(xy)
                row['added_points'] += 1
            # drop new instances whose anchor is within 12 px of a kept/new one
            anchors = [a for a in (anchor(inst_arrays(k, len(nodes))[0]) for k in keep) if a is not None]
            dedup = []
            for xy in new:
                a = anchor(np.asarray(xy, float))
                if a is not None and anchors and min(np.hypot(*(a - b)) for b in anchors) <= 12:
                    row['dup_skipped'] = row.get('dup_skipped', 0) + 1
                    continue
                if a is not None:
                    anchors.append(a)
                dedup.append(xy)
            new = dedup
            for xy in new:
                keep.append(sio.Instance.from_numpy(np.asarray(xy, float), skeleton=skel))
            lf.instances = keep + list(lf.predicted_instances)
            row['after'] = len(keep)
            summary.append(row)
            if new:
                added_for_render.append((sex, vk, fr, stem, new, nodes))
        tmp = target.with_suffix('.tmp.slp')
        labels.save(str(tmp), embed=False)
        check = sio.load_slp(str(tmp), open_videos=False)
        assert len(check.labeled_frames) == len(labels.labeled_frames)
        tmp.rename(target)
        log('WROTE', target)
    # verification sheets for everything added in this step
    vids = {}
    for sex, vk, fr, stem, new, nodes in added_for_render:
        vids.setdefault(vk, sio.load_video(str(video_paths[vk])))
        img = to_bgr(vids[vk][fr])
        male = sex == 'male'
        tiles = []
        for k, xy in enumerate(new):
            pts = xy[np.isfinite(xy).all(axis=1)]
            ctr = (pts.min(axis=0) + pts.max(axis=0)) / 2

            def layers(t, x0, y0, s, xy=xy):
                draw_pose(t, xy, nodes, x0, y0, s, 'target', MALE_EDGES if male else None)
            tiles.append((f'A{k}', make_tile(img, ctr[0], ctr[1], 144 if male else 80, 2, [layers], f'A{k}')))
        save_sheets(tiles, 5 if male else 9, 5 if male else 8, f'added_{ver}_{stem}')
    (BASE / f'apply_summary_{ver}.json').write_text(json.dumps(summary, indent=1))
    log('APPLY_COMPLETE', ver, json.dumps(summary))
    return 0


if __name__ == '__main__':
    sys.exit(main())
