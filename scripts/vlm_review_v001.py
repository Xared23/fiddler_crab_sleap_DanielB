#!/usr/bin/env python3
"""VLM review v001: low-threshold predictions + review sheets.

Stages (run only inside Slurm):
  predict  GPU. Male and female models on every review frame, centroid
           threshold 0.05 / keypoint threshold 0.2, no cap. One SLP per
           (sex model, video) under vlm_frames/review_v001/predictions/.
  render   CPU. Contact sheets + per-frame manifests under
           vlm_frames/review_v001/{sheets,manifests}/.

Human label files are opened read-only and never written.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path('/scratch/gpfs/WBIALEK/db8682/fiddler_crab_sleap')
BASE = ROOT / 'vlm_frames/review_v001'
CFG = BASE / 'config.json'
PRED_DIR = BASE / 'predictions'
SHEET_DIR = BASE / 'sheets'
MAN_DIR = BASE / 'manifests'

MALE_NODES = ['Shell', 'Shoulder', 'Elbow', 'Claw', 'Arm']
MALE_EDGES = [('Shell', 'Shoulder'), ('Shell', 'Arm'), ('Shoulder', 'Elbow'), ('Elbow', 'Claw')]
NODE_LETTER = {'Shell': 'S', 'Shoulder': 'H', 'Elbow': 'E', 'Claw': 'C', 'Arm': 'A', 'FBody': 'F'}
# BGR colours
NODE_COLOR = {'Shell': (0, 255, 255), 'Shoulder': (255, 255, 0), 'Elbow': (0, 255, 0),
              'Claw': (0, 0, 255), 'Arm': (255, 0, 255), 'FBody': (0, 255, 255)}
CONTEXT = (190, 190, 190)
DISAGREE = (0, 165, 255)


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def read_cfg():
    return json.loads(CFG.read_text())


# ----------------------------------------------------------------- loading

def inst_arrays(inst, n_nodes):
    pts = inst.points
    xy = np.array(pts['xy'], dtype=float).reshape(n_nodes, 2)
    vis = np.array(pts['visible'], dtype=bool).reshape(n_nodes)
    xy[~vis] = np.nan
    names = pts.dtype.names or ()
    sc = np.array(pts['score'], dtype=float).reshape(n_nodes) if 'score' in names else None
    return xy, sc


def load_human(path):
    """{frame_idx: [ {xy, idx} ]} for USER instances only; node names."""
    import sleap_io as sio
    labels = sio.load_slp(str(path), open_videos=False)
    nodes = list(labels.skeletons[0].node_names)
    out = {}
    for lf in labels.labeled_frames:
        users = list(lf.user_instances)
        if not users:
            continue
        assert lf.frame_idx not in out, f'duplicate frame {lf.frame_idx} in {path}'
        out[int(lf.frame_idx)] = [{'idx': i, 'xy': inst_arrays(inst, len(nodes))[0]}
                                  for i, inst in enumerate(users)]
    return out, nodes


def load_preds(path):
    import sleap_io as sio
    labels = sio.load_slp(str(path), open_videos=False)
    nodes = list(labels.skeletons[0].node_names)
    out = {}
    for lf in labels.labeled_frames:
        rows = []
        for i, inst in enumerate(lf.instances):
            xy, sc = inst_arrays(inst, len(nodes))
            rows.append({'idx': i, 'xy': xy, 'node_scores': sc,
                         'score': float(getattr(inst, 'score', np.nan))})
        out[int(lf.frame_idx)] = rows
    return out, nodes


def frames_by_video(cfg):
    hm, _ = load_human(ROOT / cfg['human']['male'])
    hf, _ = load_human(ROOT / cfg['human']['female'])
    frames = {'clip': sorted(set(hm) | set(hf))}
    for sex in ('male', 'female'):
        for vk, fl in cfg['new_frames'][sex].items():
            frames.setdefault(vk, [])
            frames[vk] = sorted(set(frames[vk]) | set(fl))
    return frames


# ----------------------------------------------------------------- predict

def stage_predict(cfg):
    import torch
    from sleap_nn.inference.predictor import Predictor
    assert torch.cuda.is_available(), 'GPU required'
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    frames = frames_by_video(cfg)
    (PRED_DIR / 'frames.json').write_text(json.dumps(frames, indent=1))
    for sex in ('male', 'female'):
        todo = [vk for vk in frames if not (PRED_DIR / f'{sex}_{vk}.slp').exists()]
        if not todo:
            continue
        predictor = Predictor.from_model_paths(
            [str(ROOT / p) for p in cfg['models'][sex]], device='cuda', batch_size=1,
            peak_threshold=.2, max_instances=None, tracker_config=None, filter_config=None)
        for vk in todo:
            target = PRED_DIR / f'{sex}_{vk}.slp'
            log('PREDICT', sex, vk, len(frames[vk]), 'frames')
            labels = predictor.predict(
                str(ROOT / cfg['videos'][vk]), frames=list(frames[vk]), make_labels=True,
                clean_empty_frames=False, peak_threshold=.2,
                centroid_threshold=cfg['centroid_threshold'],
                keypoint_threshold=cfg['keypoint_threshold'], max_instances=None,
                return_confmaps=False, return_crops=False)
            tmp = target.with_suffix('.tmp.slp')
            labels.save(str(tmp), embed=False)
            tmp.rename(target)
            n = sum(len(lf.instances) for lf in labels.labeled_frames)
            log('SAVED', target.name, 'frames', len(labels.labeled_frames), 'instances', n)
        del predictor
        torch.cuda.empty_cache()


# ----------------------------------------------------------------- geometry

def anchor(xy):
    """Shell/FBody if finite, else mean of finite nodes, else None."""
    if np.isfinite(xy[0]).all():
        return xy[0]
    ok = np.isfinite(xy).all(axis=1)
    return xy[ok].mean(axis=0) if ok.any() else None


def nearest(p, others):
    """min distance from point p to a list of points (None entries skipped)."""
    best = np.inf
    for q in others:
        if q is not None:
            best = min(best, float(np.hypot(*(p - q))))
    return best


def match(human, preds, radius=15.0):
    """One-to-one human<->pred matching by anchor distance."""
    from scipy.optimize import linear_sum_assignment
    if not human or not preds:
        return {}
    ha = [anchor(h['xy']) for h in human]
    pa = [anchor(p['xy']) for p in preds]
    d = np.full((len(ha), len(pa)), 1e6)
    for i, a in enumerate(ha):
        for j, b in enumerate(pa):
            if a is not None and b is not None:
                d[i, j] = np.hypot(*(a - b))
    r, c = linear_sum_assignment(d)
    return {int(i): int(j) for i, j in zip(r, c) if d[i, j] <= radius}


# ----------------------------------------------------------------- drawing

def to_bgr(img):
    import cv2
    img = np.asarray(img)
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 1:
        return cv2.cvtColor(img[..., 0], cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


def crop(img, cx, cy, w, h=None):
    h = w if h is None else h
    H, W = img.shape[:2]
    x0 = int(round(cx)) - w // 2
    y0 = int(round(cy)) - h // 2
    out = np.full((h, w, 3), 60, np.uint8)
    xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + w, W), min(y0 + h, H)
    if xb > xa and yb > ya:
        out[ya - y0:yb - y0, xa - x0:xb - x0] = img[ya:yb, xa:xb]
    return out, x0, y0


def tp(x, y, x0, y0, s):
    """video px (pixel-centre convention) -> tile px after cv2.resize."""
    return (int(round((x - x0 + .5) * s - .5)), int(round((y - y0 + .5) * s - .5)))


def draw_pose(t, xy, nodes, x0, y0, s, style='target', edges=None, score_color=None):
    import cv2
    H, W = t.shape[:2]
    idx = {n: i for i, n in enumerate(nodes)}
    if style == 'context':
        p = anchor(xy)
        if p is not None:
            cv2.circle(t, tp(p[0], p[1], x0, y0, s), 2, CONTEXT, -1, cv2.LINE_AA)
        return
    if edges:
        for a, b in edges:
            pa, pb = xy[idx[a]], xy[idx[b]]
            if np.isfinite(pa).all() and np.isfinite(pb).all():
                cv2.line(t, tp(*pa, x0, y0, s), tp(*pb, x0, y0, s), (235, 235, 235), 1, cv2.LINE_AA)
    for n, i in idx.items():
        p = xy[i]
        if np.isfinite(p).all():
            col = score_color if (score_color is not None and i == 0) else NODE_COLOR.get(n, (255, 255, 255))
            cv2.circle(t, tp(*p, x0, y0, s), 5 if i == 0 else 4, col, 1, cv2.LINE_AA)


def draw_x(t, p, x0, y0, s, col=DISAGREE, r=4):
    import cv2
    u, v = tp(p[0], p[1], x0, y0, s)
    cv2.line(t, (u - r, v - r), (u + r, v + r), col, 1, cv2.LINE_AA)
    cv2.line(t, (u - r, v + r), (u + r, v - r), col, 1, cv2.LINE_AA)


def put_label(t, text, col=(255, 255, 255), org=(2, 2), scale=.42):
    import cv2
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = org
    cv2.rectangle(t, (x, y), (x + w + 3, y + h + base + 2), (0, 0, 0), -1)
    cv2.putText(t, text, (x + 1, y + h + 1), cv2.FONT_HERSHEY_SIMPLEX, scale, col, 1, cv2.LINE_AA)


def ticks(t, cx, cy, x0, y0, s):
    import cv2
    u, v = tp(cx, cy, x0, y0, s)
    H, W = t.shape[:2]
    for a, b in [((u, 0), (u, 7)), ((u, H - 8), (u, H - 1)), ((0, v), (7, v)), ((W - 8, v), (W - 1, v))]:
        cv2.line(t, a, b, (255, 255, 255), 2)


def make_tile(img, cx, cy, crop_px, s, layers, label, label_col=(255, 255, 255), border=None):
    import cv2
    c, x0, y0 = crop(img, cx, cy, crop_px)
    t = cv2.resize(c, (crop_px * s, crop_px * s), interpolation=cv2.INTER_CUBIC)
    for fn in layers:
        fn(t, x0, y0, s)
    ticks(t, cx, cy, x0, y0, s)
    put_label(t, label, label_col)
    if border is not None:
        cv2.rectangle(t, (0, 0), (t.shape[1] - 1, t.shape[0] - 1), border, 2)
    return t


def save_sheets(tiles, cols, rows, stem):
    """tiles: list of (id, image). Writes stem_NN.jpg; returns {id: (sheet, slot)}."""
    import cv2
    per = cols * rows
    where = {}
    for k in range(0, len(tiles), per):
        chunk = tiles[k:k + per]
        th, tw = chunk[0][1].shape[:2]
        g = 2
        n_rows = (len(chunk) + cols - 1) // cols
        sheet = np.full((n_rows * (th + g) - g, cols * (tw + g) - g, 3), 25, np.uint8)
        name = f'{stem}_{k // per + 1:02d}.jpg'
        for m, (tid, img) in enumerate(chunk):
            r, c = divmod(m, cols)
            sheet[r * (th + g):r * (th + g) + th, c * (tw + g):c * (tw + g) + tw] = img
            where[tid] = [name, m + 1]
        cv2.imwrite(str(SHEET_DIR / name), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return where


def score_col(sc):
    if not np.isfinite(sc):
        return (200, 200, 200)
    return (0, 220, 0) if sc >= .5 else ((0, 220, 255) if sc >= .2 else (0, 0, 255))


# ----------------------------------------------------------------- render

def other_sex_note(p, others, radius):
    best, sc = np.inf, None
    for o in others:
        a = anchor(o['xy'])
        if a is None:
            continue
        d = float(np.hypot(*(p - a)))
        if d < best:
            best, sc = d, o['score']
    return sc if best <= radius else None


def render_human(sex, frame, img, human, hnodes, own, onodes, other, stem, manifest):
    """QC tiles for each human instance + candidate tiles for unlabeled predictions."""
    male = sex == 'male'
    edges = MALE_EDGES if male else None
    crop_px, s, cols, rows = (112, 2, 7, 6) if male else (80, 2, 9, 8)
    m = match(human, own)
    hanch = [anchor(h['xy']) for h in human]
    # ---- QC tiles
    qc = []
    for h in human:
        i = h['idx']
        a = hanch[i]
        if a is None:
            continue
        flags = []
        bad_nodes = []
        if i not in m:
            flags.append('nomatch')
        else:
            pxy = own[m[i]]['xy']
            for k, n in enumerate(hnodes):
                if np.isfinite(h['xy'][k]).all() and np.isfinite(pxy[k]).all():
                    if np.hypot(*(h['xy'][k] - pxy[k])) > 10:
                        bad_nodes.append(k)
            if bad_nodes:
                flags.append('nodes:' + ''.join(NODE_LETTER[hnodes[k]] for k in bad_nodes))
        osc = other_sex_note(a, other, 12 if male else 15)
        if osc is not None and osc >= .3:
            flags.append(('f' if male else 'm') + f'{osc:.1f}')
        qc.append((i, a, flags, bad_nodes))
    qc.sort(key=lambda r: (not r[2], r[1][1], r[1][0]))
    tiles = []
    for i, a, flags, bad_nodes in qc:
        def layers(t, x0, y0, s, i=i, bad_nodes=bad_nodes):
            for h in human:
                if h['idx'] != i:
                    draw_pose(t, h['xy'], hnodes, x0, y0, s, 'context')
            draw_pose(t, human[i]['xy'], hnodes, x0, y0, s, 'target', edges)
            if i in m:
                for k in bad_nodes:
                    draw_x(t, own[m[i]]['xy'][k], x0, y0, s)
        ctr = a if male else a
        if male:
            pts = human[i]['xy'][np.isfinite(human[i]['xy']).all(axis=1)]
            ctr = (pts.min(axis=0) + pts.max(axis=0)) / 2
        lab = f'Q{i}' + (' ' + ' '.join(flags) if flags else '')
        tiles.append((f'Q{i}', make_tile(img, ctr[0], ctr[1], crop_px, s, [layers], lab,
                                         (0, 0, 255) if flags else (255, 255, 255),
                                         (0, 0, 255) if flags else None)))
    where = save_sheets(tiles, cols, rows, f'{stem}_qc') if tiles else {}
    for i, a, flags, bad_nodes in qc:
        manifest['qc'].append({'id': f'Q{i}', 'human_index': i, 'anchor': [round(float(v), 1) for v in a],
                               'flags': flags, 'sheet': where[f'Q{i}']})
    # ---- candidates: own-sex predictions not near any human label
    cands = []
    for p in own:
        a = anchor(p['xy'])
        if a is None or not (0 <= a[0] < img.shape[1] and 0 <= a[1] < img.shape[0]):
            continue
        d_anchor = nearest(a, hanch)
        if male:
            # labels with missing Shell: compare against Shoulder too
            d_sh = nearest(a, [h['xy'][1] if np.isfinite(h['xy'][1]).all() else None for h in human])
            if d_anchor <= 15 or d_sh <= 25:
                continue
        elif d_anchor <= 12:
            continue
        cands.append((p, a))
    cands.sort(key=lambda r: -r[0]['score'])
    tiles = []
    for p, a in cands:
        j = p['idx']
        osc = other_sex_note(a, other, 12 if male else 15)
        lab = f'C{j} {p["score"]:.2f}' + ('' if osc is None else (' f' if male else ' m') + f'{osc:.1f}')

        def layers(t, x0, y0, s, p=p):
            for h in human:
                draw_pose(t, h['xy'], hnodes, x0, y0, s, 'context')
            draw_pose(t, p['xy'], onodes, x0, y0, s, 'target', edges)
        tiles.append((f'C{j}', make_tile(img, a[0], a[1], crop_px, s, [layers], lab, (0, 255, 255))))
    where = save_sheets(tiles, cols, rows, f'{stem}_cand') if tiles else {}
    for p, a in cands:
        j = p['idx']
        manifest['candidates'].append({'id': f'C{j}', 'pred_index': j, 'score': round(p['score'], 3),
                                       'anchor': [round(float(v), 1) for v in a],
                                       'other_sex_score': other_sex_note(a, other, 12 if male else 15),
                                       'sheet': where[f'C{j}']})


def render_new(sex, frame, img, own, onodes, other, onodes_other, stem, manifest):
    """Overview tiles with all seeds drawn + review sheet for doubtful seeds."""
    import cv2
    male = sex == 'male'
    edges = MALE_EDGES if male else None
    gx, gy, s, margin = (4, 4, .8, 20) if male else (5, 5, 1.0, 16)
    H, W = img.shape[:2]
    anch = [anchor(p['xy']) for p in own]
    # doubtful seeds: low score or near-duplicate
    dup = set()
    for i in range(len(own)):
        for j in range(i + 1, len(own)):
            if anch[i] is not None and anch[j] is not None and np.hypot(*(anch[i] - anch[j])) <= (15 if male else 10):
                dup.update((i, j))
    for p, a in zip(own, anch):
        osc = other_sex_note(a, other, 12 if male else 15) if a is not None else None
        manifest['seeds'].append({'id': f'S{p["idx"]}', 'pred_index': p['idx'], 'score': round(p['score'], 3),
                                  'anchor': None if a is None else [round(float(v), 1) for v in a],
                                  'duplicate_suspect': p['idx'] in dup, 'other_sex_score': osc,
                                  'review_tile': bool(p['score'] < .4 or p['idx'] in dup or (osc is not None and osc >= .3))})
    # ---- overview tiles
    rw, rh = W // gx, H // gy
    for r in range(gy):
        for c in range(gx):
            x0 = max(c * rw - margin, 0)
            y0 = max(r * rh - margin, 0)
            x1 = min((c + 1) * rw + margin, W)
            y1 = min((r + 1) * rh + margin, H)
            t = cv2.resize(img[y0:y1, x0:x1], (int(round((x1 - x0) * s)), int(round((y1 - y0) * s))),
                           interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_NEAREST)
            for o in other:
                a = anchor(o['xy'])
                if a is not None and o['score'] >= .2 and x0 <= a[0] < x1 and y0 <= a[1] < y1:
                    u, v = tp(a[0], a[1], x0, y0, s)
                    cv2.rectangle(t, (u - 5, v - 5), (u + 5, v + 5), CONTEXT, 1)
            for p, a in zip(own, anch):
                if a is None or not (x0 - 30 <= a[0] < x1 + 30 and y0 - 30 <= a[1] < y1 + 30):
                    continue
                if male:
                    for k in range(1, len(onodes)):
                        q = p['xy'][k]
                        if np.isfinite(q).all():
                            cv2.circle(t, tp(*q, x0, y0, s), 2, NODE_COLOR[onodes[k]], -1)
                u, v = tp(a[0], a[1], x0, y0, s)
                cv2.circle(t, (u, v), 7, score_col(p['score']), 1, cv2.LINE_AA)
                cv2.putText(t, str(p['idx']), (u + 7, v - 6), cv2.FONT_HERSHEY_SIMPLEX, .36,
                            (255, 255, 255), 1, cv2.LINE_AA)
            # coordinate ticks every 100 px, labels every 200 px (video px)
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
    # ---- doubtful seed sheet
    crop_px, ts, cols, rows = (112, 2, 7, 6) if male else (80, 2, 9, 8)
    tiles = []
    for seed in manifest['seeds']:
        if not seed['review_tile'] or seed['anchor'] is None:
            continue
        p = own[seed['pred_index']]
        a = np.array(seed['anchor'])
        flags = (' dup' if seed['duplicate_suspect'] else '') + (
            '' if seed['other_sex_score'] is None else (' f' if male else ' m') + f'{seed["other_sex_score"]:.1f}')

        def layers(t, x0, y0, s, p=p):
            for q in own:
                if q['idx'] != p['idx']:
                    draw_pose(t, q['xy'], onodes, x0, y0, s, 'context')
            draw_pose(t, p['xy'], onodes, x0, y0, s, 'target', edges)
        tiles.append((seed['id'], make_tile(img, a[0], a[1], crop_px, ts, [layers],
                                            f'{seed["id"]} {p["score"]:.2f}{flags}', (0, 255, 255))))
    where = save_sheets(tiles, cols, rows, f'{stem}_seed') if tiles else {}
    for seed in manifest['seeds']:
        seed['sheet'] = where.get(seed['id'])


def stage_render(cfg, only=None):
    import sleap_io as sio
    SHEET_DIR.mkdir(parents=True, exist_ok=True)
    MAN_DIR.mkdir(parents=True, exist_ok=True)
    human = {sex: load_human(ROOT / cfg['human'][sex]) for sex in ('male', 'female')}
    preds = {}
    for f in sorted(PRED_DIR.glob('*.slp')):
        if f.name.endswith('.tmp.slp'):
            continue
        sex, vk = f.stem.split('_', 1)
        preds[(sex, vk)] = load_preds(f)
    jobs = []  # (set, sex, vk, frame)
    for sex in ('male', 'female'):
        for fr in sorted(human[sex][0]):
            jobs.append((f'{sex}_human', sex, 'clip', fr))
        for vk, fl in cfg['new_frames'][sex].items():
            for fr in fl:
                jobs.append((f'{sex}_new', sex, vk, fr))
    if only:
        jobs = [j for j in jobs if j[0] in only]
    summary = []
    videos = {}
    for vk in sorted({j[2] for j in jobs}):
        videos[vk] = sio.load_video(str(ROOT / cfg['videos'][vk]))
    # decode each (video, frame) once
    for vk in videos:
        for fr in sorted({j[3] for j in jobs if j[2] == vk}):
            img = to_bgr(videos[vk][fr])
            for setname, sex, _, _ in [j for j in jobs if j[2] == vk and j[3] == fr]:
                other_sex = 'female' if sex == 'male' else 'male'
                own, onodes = preds[(sex, vk)][0].get(fr, []), preds[(sex, vk)][1]
                other = preds[(other_sex, vk)][0].get(fr, [])
                stem = f'{setname}_{vk}_f{fr:06d}'
                manifest = {'set': setname, 'sex': sex, 'video_key': vk, 'video': cfg['videos'][vk],
                            'frame_idx': fr, 'qc': [], 'candidates': [], 'seeds': [], 'overview': [],
                            'pred_slp': f'vlm_frames/review_v001/predictions/{sex}_{vk}.slp',
                            'pred_nodes': onodes}
                if setname.endswith('human'):
                    hl, hn = human[sex][0][fr], human[sex][1]
                    manifest['human_slp'] = cfg['human'][sex]
                    manifest['human_nodes'] = hn
                    render_human(sex, fr, img, hl, hn, own, onodes, other, stem, manifest)
                else:
                    render_new(sex, fr, img, own, onodes, other, preds[(other_sex, vk)][1], stem, manifest)
                (MAN_DIR / f'{stem}.json').write_text(json.dumps(manifest, indent=1, default=float))
                n_sheets = len({tuple(x['sheet']) [0] if x.get('sheet') else None
                                for k in ('qc', 'candidates', 'seeds') for x in manifest[k]} - {None})
                row = {'stem': stem, 'qc': len(manifest['qc']),
                       'qc_flagged': sum(bool(x['flags']) for x in manifest['qc']),
                       'candidates': len(manifest['candidates']), 'seeds': len(manifest['seeds']),
                       'seeds_review': sum(x['review_tile'] for x in manifest['seeds']),
                       'sheets': n_sheets, 'overview': len(manifest['overview'])}
                summary.append(row)
                log('RENDERED', row)
    (BASE / 'render_summary.json').write_text(json.dumps(summary, indent=1))
    log('RENDER_COMPLETE', len(summary), 'frames')


LOW_THRESHOLD = 0.01


def female_frames(cfg):
    hf, _ = load_human(ROOT / cfg['human']['female'])
    frames = {'clip': sorted(hf)}
    for vk, fl in cfg['new_frames']['female'].items():
        frames[vk] = sorted(fl)
    return frames


def stage_predict_low(cfg):
    """Female model only, centroid threshold 0.01, on all female review frames."""
    import torch
    from sleap_nn.inference.predictor import Predictor
    assert torch.cuda.is_available(), 'GPU required'
    frames = female_frames(cfg)
    predictor = Predictor.from_model_paths(
        [str(ROOT / p) for p in cfg['models']['female']], device='cuda', batch_size=1,
        peak_threshold=.2, max_instances=None, tracker_config=None, filter_config=None)
    for vk, fl in frames.items():
        target = PRED_DIR / f'femalelow_{vk}.slp'
        if target.exists():
            continue
        log('PREDICT_LOW', vk, len(fl), 'frames')
        labels = predictor.predict(
            str(ROOT / cfg['videos'][vk]), frames=list(fl), make_labels=True,
            clean_empty_frames=False, peak_threshold=.2, centroid_threshold=LOW_THRESHOLD,
            keypoint_threshold=cfg['keypoint_threshold'], max_instances=None,
            return_confmaps=False, return_crops=False)
        tmp = target.with_suffix('.tmp.slp')
        labels.save(str(tmp), embed=False)
        tmp.rename(target)
        log('SAVED', target.name, sum(len(lf.instances) for lf in labels.labeled_frames))


def stage_render_low(cfg):
    """Tiles for 0.01-threshold female detections not already covered by a 0.05
    seed / human label (10 px) -> <stem>_low_NN.jpg; manifest gets a 'low' list."""
    import sleap_io as sio
    frames = female_frames(cfg)
    human, hnodes = load_human(ROOT / cfg['human']['female'])
    for vk, fl in frames.items():
        low, lnodes = load_preds(PRED_DIR / f'femalelow_{vk}.slp')
        seeds, _ = load_preds(PRED_DIR / f'female_{vk}.slp')
        males, _ = load_preds(PRED_DIR / f'male_{vk}.slp')
        video = sio.load_video(str(ROOT / cfg['videos'][vk]))
        for fr in fl:
            setname = 'female_human' if vk == 'clip' else 'female_new'
            stem = f'{setname}_{vk}_f{fr:06d}'
            mpath = MAN_DIR / f'{stem}.json'
            manifest = json.loads(mpath.read_text())
            covered = [anchor(p['xy']) for p in seeds.get(fr, [])]
            if vk == 'clip':
                covered += [anchor(h['xy']) for h in human[fr]]
            context = [p for p in seeds.get(fr, [])]
            ctx_h = human.get(fr, []) if vk == 'clip' else []
            items = []
            for p in low.get(fr, []):
                a = anchor(p['xy'])
                if a is None or nearest(a, covered) <= 10:
                    continue
                items.append((p, a))
            items.sort(key=lambda r: -r[0]['score'])
            img = to_bgr(video[fr]) if items else None
            tiles = []
            for p, a in items:
                osc = other_sex_note(a, males.get(fr, []), 15)

                def layers(t, x0, y0, s, p=p):
                    for q in context:
                        draw_pose(t, q['xy'], lnodes, x0, y0, s, 'context')
                    for h in ctx_h:
                        draw_pose(t, h['xy'], hnodes, x0, y0, s, 'context')
                    draw_pose(t, p['xy'], lnodes, x0, y0, s, 'target')
                lab = f'L{p["idx"]} {p["score"]:.2f}' + ('' if osc is None else f' m{osc:.1f}')
                tiles.append((f'L{p["idx"]}', make_tile(img, a[0], a[1], 80, 2, [layers], lab, (0, 255, 255))))
            where = save_sheets(tiles, 9, 8, f'{stem}_low') if tiles else {}
            manifest['low_slp'] = f'vlm_frames/review_v001/predictions/femalelow_{vk}.slp'
            manifest['low'] = [{'id': f'L{p["idx"]}', 'pred_index': p['idx'], 'score': round(p['score'], 3),
                                'anchor': [round(float(v), 1) for v in a],
                                'male_score': other_sex_note(a, males.get(fr, []), 15),
                                'sheet': where[f'L{p["idx"]}']} for p, a in items]
            mpath.write_text(json.dumps(manifest, indent=1, default=float))
            log('RENDERED_LOW', stem, len(items), 'tiles', len(set(v[0] for v in where.values())), 'sheets')


def main():
    assert os.environ.get('SLURM_JOB_ID'), 'Run only inside Slurm'
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['predict', 'render', 'predict_render', 'low'])
    ap.add_argument('--only', nargs='*', default=None)
    a = ap.parse_args()
    cfg = read_cfg()
    if a.stage in ('predict', 'predict_render'):
        stage_predict(cfg)
    if a.stage in ('render', 'predict_render'):
        stage_render(cfg, a.only)
    if a.stage == 'low':
        stage_predict_low(cfg)
        stage_render_low(cfg)
    return 0


if __name__ == '__main__':
    sys.exit(main())
