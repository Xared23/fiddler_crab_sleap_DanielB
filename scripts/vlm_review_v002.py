#!/usr/bin/env python3
"""VLM review v002: precision QC of every VLM-originated label in the v001 files,
plus a recall pass for missed males (esp. extended major claw) on the new male
frames.

Stage `render` (GPU for the 0.01 male predictions; rest CPU):
  - male model at centroid threshold 0.01 on the 10 new male frames
    -> vlm_frames/review_v002/predictions/malelow_<video>.slp
  - QC sheets (`_qc_NN`): one tile per VLM-originated instance, ID V<i> = index
    in that frame's user-instance list of the v001 file.
  - overview tiles (`_ov_rRcC`) for the 10 new male frames, 0.8x, with current
    labels (cyan circle = Shell, red dot = Claw) and unmatched 0.01 detections
    (magenta square + ID L<j>).
  - candidate sheets (`_low_NN`) for those unmatched 0.01 detections.
Manifests: vlm_frames/review_v002/manifests/<stem>.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vlm_review_v001 import (ROOT, MALE_EDGES, CONTEXT, anchor, draw_pose, inst_arrays,  # noqa: E402
                             load_preds, log, make_tile, nearest, read_cfg, save_sheets,
                             to_bgr, tp)
import vlm_review_v001 as v1  # noqa: E402

BASE = ROOT / 'vlm_frames/review_v002'
PRED_DIR = BASE / 'predictions'
SHEET_DIR = BASE / 'sheets'
MAN_DIR = BASE / 'manifests'
V001 = {
    ('male', 'human'): ROOT / 'data/labels/male_vlm/danlabels.v007.vlm_revised_v001.slp',
    ('female', 'human'): ROOT / 'data/labels/female_vlm/female_labels.v002.vlm_revised_v001.slp',
    ('male', 'new'): ROOT / 'data/labels/male_vlm/male_vlm_new_v001.slp',
    ('female', 'new'): ROOT / 'data/labels/female_vlm/female_vlm_new_v001.slp',
}
LOW = 0.01


def vkey(path):
    s = Path(path).stem
    return 'clip' if s.startswith('clip') else s


def load_v001(path):
    """{(video_key, frame): [xy arrays of user instances]}, node names."""
    import sleap_io as sio
    labels = sio.load_slp(str(path), open_videos=False)
    nodes = list(labels.skeletons[0].node_names)
    out = {}
    for lf in labels.labeled_frames:
        users = list(lf.user_instances)
        if users:
            out[(vkey(lf.video.filename), int(lf.frame_idx))] = [inst_arrays(u, len(nodes))[0] for u in users]
    return out, nodes


def human_counts(sex, cfg):
    hl, _ = v1.load_human(ROOT / cfg['human'][sex])
    return {fr: len(v) for fr, v in hl.items()}


def male_new_frames(cfg):
    out = {'Crab_Cam_2_2': [192, 14016]}
    for vk, fl in cfg['new_frames']['male'].items():
        out[vk] = sorted(set(out.get(vk, [])) | set(fl))
    return out


def stage_predict(cfg):
    import torch
    from sleap_nn.inference.predictor import Predictor
    assert torch.cuda.is_available()
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    predictor = Predictor.from_model_paths(
        [str(ROOT / p) for p in cfg['models']['male']], device='cuda', batch_size=1,
        peak_threshold=.2, max_instances=None, tracker_config=None, filter_config=None)
    for vk, fl in male_new_frames(cfg).items():
        target = PRED_DIR / f'malelow_{vk}.slp'
        if target.exists():
            continue
        log('PREDICT_LOW male', vk, fl)
        labels = predictor.predict(str(ROOT / cfg['videos'][vk]), frames=list(fl), make_labels=True,
                                   clean_empty_frames=False, peak_threshold=.2, centroid_threshold=LOW,
                                   keypoint_threshold=cfg['keypoint_threshold'], max_instances=None,
                                   return_confmaps=False, return_crops=False)
        tmp = target.with_suffix('.tmp.slp')
        labels.save(str(tmp), embed=False)
        tmp.rename(target)


def qc_tiles(img, insts, nodes, start, male, stem, manifest):
    edges = MALE_EDGES if male else None
    crop_px, cols, rows = (112, 7, 6) if male else (80, 9, 8)
    items = []
    for i in range(start, len(insts)):
        xy = insts[i]
        pts = xy[np.isfinite(xy).all(axis=1)]
        if not len(pts):
            continue
        ctr = (pts.min(axis=0) + pts.max(axis=0)) / 2
        items.append((i, ctr))
    items.sort(key=lambda r: (round(r[1][1] / 400), r[1][0]))  # bands of 400 px, left->right
    tiles = []
    for i, ctr in items:
        def layers(t, x0, y0, s, i=i):
            for k, o in enumerate(insts):
                if k != i:
                    draw_pose(t, o, nodes, x0, y0, s, 'context')
            draw_pose(t, insts[i], nodes, x0, y0, s, 'target', edges)
        a = anchor(insts[i])
        tiles.append((f'V{i}', make_tile(img, ctr[0], ctr[1], crop_px, 2, [layers], f'V{i}')))
    where = save_sheets(tiles, cols, rows, f'{stem}_qc') if tiles else {}
    manifest['qc'] = [{'id': f'V{i}', 'index': i, 'center': [round(float(c), 1) for c in ctr],
                       'sheet': where[f'V{i}']} for i, ctr in items]


def overview_and_low(img, insts, nodes, low, lnodes, stem, manifest):
    import cv2
    anchors = [anchor(x) for x in insts]
    unmatched = []
    for p in low:
        a = anchor(p['xy'])
        if a is None or nearest(a, anchors) <= 15:
            continue
        unmatched.append((p, a))
    H, W = img.shape[:2]
    gx, gy, s, margin = 4, 4, .8, 20
    rw, rh = W // gx, H // gy
    for r in range(gy):
        for c in range(gx):
            x0, y0 = max(c * rw - margin, 0), max(r * rh - margin, 0)
            x1, y1 = min((c + 1) * rw + margin, W), min((r + 1) * rh + margin, H)
            t = cv2.resize(img[y0:y1, x0:x1], (int(round((x1 - x0) * s)), int(round((y1 - y0) * s))),
                           interpolation=cv2.INTER_AREA)
            for xy in insts:
                a = anchor(xy)
                if a is None:
                    continue
                cv2.circle(t, tp(a[0], a[1], x0, y0, s), 6, (255, 255, 0), 1, cv2.LINE_AA)
                if np.isfinite(xy[3]).all():
                    cv2.circle(t, tp(*xy[3], x0, y0, s), 2, (0, 0, 255), -1)
            for p, a in unmatched:
                u, v = tp(a[0], a[1], x0, y0, s)
                cv2.rectangle(t, (u - 7, v - 7), (u + 7, v + 7), (255, 0, 255), 1)
                cv2.putText(t, f'L{p["idx"]}', (u + 8, v - 6), cv2.FONT_HERSHEY_SIMPLEX, .36,
                            (255, 0, 255), 1, cv2.LINE_AA)
            for X in range((x0 // 100 + 1) * 100, x1, 100):
                u = tp(X, 0, x0, y0, s)[0]
                cv2.line(t, (u, 0), (u, 10 if X % 200 == 0 else 5), (255, 255, 255), 1)
                if X % 200 == 0:
                    cv2.putText(t, str(X), (u + 2, 20), cv2.FONT_HERSHEY_SIMPLEX, .38, (255, 255, 255), 1, cv2.LINE_AA)
            for Y in range((y0 // 100 + 1) * 100, y1, 100):
                v = tp(0, Y, x0, y0, s)[1]
                cv2.line(t, (0, v), (10 if Y % 200 == 0 else 5, v), (255, 255, 255), 1)
                if Y % 200 == 0:
                    cv2.putText(t, str(Y), (12, v + 4), cv2.FONT_HERSHEY_SIMPLEX, .38, (255, 255, 255), 1, cv2.LINE_AA)
            name = f'{stem}_ov_r{r}c{c}.jpg'
            cv2.imwrite(str(SHEET_DIR / name), t, [cv2.IMWRITE_JPEG_QUALITY, 88])
            manifest['overview'].append({'file': name, 'x0': x0, 'y0': y0, 'x1': x1, 'y1': y1, 'scale': s})
    unmatched.sort(key=lambda r: -r[0]['score'])
    tiles = []
    for p, a in unmatched:
        def layers(t, x0, y0, s, p=p):
            for xy in insts:
                draw_pose(t, xy, nodes, x0, y0, s, 'context')
            draw_pose(t, p['xy'], lnodes, x0, y0, s, 'target', MALE_EDGES)
        tiles.append((f'L{p["idx"]}', make_tile(img, a[0], a[1], 112, 2, [layers],
                                                 f'L{p["idx"]} {p["score"]:.2f}', (255, 0, 255))))
    where = save_sheets(tiles, 7, 6, f'{stem}_low') if tiles else {}
    manifest['low'] = [{'id': f'L{p["idx"]}', 'pred_index': p['idx'], 'score': round(p['score'], 3),
                        'anchor': [round(float(v), 1) for v in a], 'sheet': where[f'L{p["idx"]}']}
                       for p, a in unmatched]


def stage_render(cfg):
    import sleap_io as sio
    SHEET_DIR.mkdir(parents=True, exist_ok=True)
    MAN_DIR.mkdir(parents=True, exist_ok=True)
    hcount = {sex: human_counts(sex, cfg) for sex in ('male', 'female')}
    jobs = []  # (sex, kind, vk, frame, start_index)
    data = {}
    for (sex, kind), path in V001.items():
        d, nodes = load_v001(path)
        data[(sex, kind)] = (d, nodes)
        for (vk, fr) in sorted(d):
            start = hcount[sex][fr] if kind == 'human' else 0
            jobs.append((sex, kind, vk, fr, start))
    lows = {vk: load_preds(PRED_DIR / f'malelow_{vk}.slp') for vk in male_new_frames(cfg)}
    videos = {vk: sio.load_video(str(ROOT / cfg['videos'][vk])) for vk in {j[2] for j in jobs}}
    summary = []
    for vk in videos:
        for fr in sorted({j[3] for j in jobs if j[2] == vk}):
            img = to_bgr(videos[vk][fr])
            for sex, kind, _, _, start in [j for j in jobs if j[2] == vk and j[3] == fr]:
                d, nodes = data[(sex, kind)]
                insts = d[(vk, fr)]
                stem = f'{sex}_{kind}_{vk}_f{fr:06d}'
                manifest = {'sex': sex, 'kind': kind, 'video_key': vk, 'frame_idx': fr,
                            'v001_slp': str(V001[(sex, kind)].relative_to(ROOT)), 'nodes': nodes,
                            'first_vlm_index': start, 'n_instances': len(insts),
                            'qc': [], 'overview': [], 'low': []}
                if len(insts) > start:
                    qc_tiles(img, insts, nodes, start, sex == 'male', stem, manifest)
                if sex == 'male' and kind == 'new':
                    low, lnodes = lows[vk][0].get(fr, []), lows[vk][1]
                    manifest['low_slp'] = f'vlm_frames/review_v002/predictions/malelow_{vk}.slp'
                    overview_and_low(img, insts, nodes, low, lnodes, stem, manifest)
                (MAN_DIR / f'{stem}.json').write_text(json.dumps(manifest, indent=1, default=float))
                sheets = sorted({x['sheet'][0] for k in ('qc', 'low') for x in manifest[k]})
                row = {'stem': stem, 'qc_tiles': len(manifest['qc']), 'low_tiles': len(manifest['low']),
                       'sheets': sheets}
                summary.append(row)
                log('RENDERED', row)
    (BASE / 'render_summary.json').write_text(json.dumps(summary, indent=1))
    log('RENDER_COMPLETE', len(summary))


def main():
    assert os.environ.get('SLURM_JOB_ID'), 'Run only inside Slurm'
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['render'])
    ap.parse_args()
    cfg = read_cfg()
    stage_predict(cfg)
    stage_render(cfg)
    return 0


if __name__ == '__main__':
    sys.exit(main())
