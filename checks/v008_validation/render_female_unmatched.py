#!/usr/bin/env python3
"""Crop sheets of v008 female detections that match no human label (and human
labels v008 missed) on held-out clip frames 481 and 1252.

Matching is identical to VALIDATION_v008.json 'female/v008/human_original/clip2'
at 20 px (validate_v008.match_pairs). Predictions come from the saved
predictions_female_v008_clip.npz (no new inference). Output: female_unmatched/.
"""
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import validate_v008 as V  # noqa: E402

vp = V.vp
OUT = HERE / 'female_unmatched'
WIN, SCALE, COLS = 160, 2.5, 5           # crop window (px), upscale, tiles per row
TILE = int(WIN * SCALE)
RED, GREEN, YELLOW, BLUE = (0, 0, 255), (0, 200, 0), (0, 220, 255), (255, 140, 0)


def tile(img, x, y, others_pred, humans, title, kind):
    h, w = img.shape[:2]
    x0 = int(round(x)) - WIN // 2
    y0 = int(round(y)) - WIN // 2
    crop = np.full((WIN, WIN, 3), 40, np.uint8)
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x0 + WIN, w), min(y0 + WIN, h)
    crop[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    t = cv2.resize(crop, (TILE, TILE), interpolation=cv2.INTER_CUBIC)
    P = lambda px, py: (int(round((px - x0) * SCALE)), int(round((py - y0) * SCALE)))  # noqa: E731
    for hx, hy in humans:                       # human labels: green +
        if x0 <= hx < x0 + WIN and y0 <= hy < y0 + WIN:
            cv2.drawMarker(t, P(hx, hy), GREEN, cv2.MARKER_CROSS, 18, 2)
    for ox, oy in others_pred:                  # other v008 detections: small yellow dot
        if x0 <= ox < x0 + WIN and y0 <= oy < y0 + WIN:
            cv2.circle(t, P(ox, oy), 4, YELLOW, -1)
    col = RED if kind == 'unmatched' else BLUE  # subject: red ring (detection) / blue ring (missed human label)
    cv2.circle(t, P(x, y), int(20 * SCALE), col, 2)
    cv2.rectangle(t, (0, 0), (TILE, 26), (0, 0, 0), -1)
    cv2.putText(t, title, (5, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return t


def sheets(tiles, stem):
    paths = []
    for s in range(0, len(tiles), COLS * 5):
        part = tiles[s:s + COLS * 5]
        rows = (len(part) + COLS - 1) // COLS
        sheet = np.full((rows * (TILE + 4), COLS * (TILE + 4), 3), 25, np.uint8)
        for i, t in enumerate(part):
            r, c = divmod(i, COLS)
            sheet[r * (TILE + 4):r * (TILE + 4) + TILE, c * (TILE + 4):c * (TILE + 4) + TILE] = t
        p = OUT / f'{stem}_{s // (COLS * 5) + 1:02d}.jpg'
        cv2.imwrite(str(p), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
        paths.append(p.name)
    return paths


def main():
    import sleap_io as sio
    OUT.mkdir(exist_ok=False)
    truth, _ = V.truth_from(V.HUMAN['female'][0], lambda k: k[0] == 'clip' and k[1] in (481, 1252))
    d = np.load(HERE / 'predictions_female_v008_clip.npz')
    video = sio.load_video(str(vp.ROOT / vp.VIDEOS['clip']))
    rows, unmatched_tiles, missed_tiles, summary = [], [], [], {}
    for f in (481, 1252):
        T = truth[('clip', f)][:, 0]
        T = T[np.isfinite(T).all(1)]
        m = d['frame'] == f
        P, S = d['kp'][m][:, 0].astype(float), d['score'][m].astype(float)
        ok = np.isfinite(P).all(1)
        Pidx = np.flatnonzero(ok)
        ri, ci = V.match_pairs(T, P[ok], V.PRIMARY)
        matched_p = set(Pidx[ci].tolist())
        matched_t = set(ri.tolist())
        un = [i for i in range(len(P)) if i not in matched_p]
        mi = [j for j in range(len(T)) if j not in matched_t]
        summary[f] = {'human': len(T), 'detections': len(P), 'matched': len(ci),
                      'unmatched_detections': len(un), 'missed_human': len(mi)}
        img = video[f]
        img = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
        over = img.copy()
        for j, (hx, hy) in enumerate(T):
            cv2.drawMarker(over, (int(hx), int(hy)), GREEN if j in matched_t else BLUE, cv2.MARKER_CROSS, 40, 6)
        for i in range(len(P)):
            if np.isfinite(P[i]).all():
                cv2.circle(over, (int(P[i, 0]), int(P[i, 1])), 30, YELLOW if i in matched_p else RED, 6)
        for k, i in enumerate(un):
            x, y = P[i]
            dist = float(np.min(np.linalg.norm(T - P[i], axis=1))) if len(T) else float('nan')
            uid = f'F{f}-U{k + 1:02d}'
            others = [tuple(p) for jj, p in enumerate(P) if jj != i and np.isfinite(p).all()]
            unmatched_tiles.append(tile(img, x, y, others, [tuple(t) for t in T],
                                        f'{uid} score {S[i]:.2f} nearest human {dist:.0f}px', 'unmatched'))
            cv2.putText(over, uid.split('-')[1], (int(x) + 34, int(y) + 12), cv2.FONT_HERSHEY_SIMPLEX, 1.6, RED, 4)
            rows.append({'id': uid, 'kind': 'unmatched_detection', 'frame': f, 'x': round(x, 1), 'y': round(y, 1),
                         'score': round(float(S[i]), 3), 'nearest_other_px': round(dist, 1)})
        for k, j in enumerate(mi):
            x, y = T[j]
            dist = float(np.min(np.linalg.norm(P[ok] - T[j], axis=1))) if ok.any() else float('nan')
            uid = f'F{f}-M{k + 1:02d}'
            missed_tiles.append(tile(img, x, y, [tuple(p) for p in P[ok]], [tuple(t) for t in T],
                                     f'{uid} human label; nearest det {dist:.0f}px', 'missed'))
            cv2.putText(over, uid.split('-')[1], (int(x) + 34, int(y) + 12), cv2.FONT_HERSHEY_SIMPLEX, 1.6, BLUE, 4)
            rows.append({'id': uid, 'kind': 'missed_human_label', 'frame': f, 'x': round(x, 1), 'y': round(y, 1),
                         'score': '', 'nearest_other_px': round(dist, 1)})
        small = cv2.resize(over, (3840, 2160), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(OUT / f'overview_clip_f{f:04d}.jpg'), small, [cv2.IMWRITE_JPEG_QUALITY, 88])
    files = {'unmatched_detections': sheets(unmatched_tiles, 'unmatched_detections'),
             'missed_human_labels': sheets(missed_tiles, 'missed_human_labels'),
             'overviews': ['overview_clip_f0481.jpg', 'overview_clip_f1252.jpg']}
    with open(OUT / 'items.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tot = {k: sum(s[k] for s in summary.values()) for k in summary[481]}
    ref = json.load(open(HERE / 'VALIDATION_v008.json'))['results']['female/v008/human_original/clip2']['by_radius']['20']
    assert tot['matched'] == ref['tp'] and tot['unmatched_detections'] == ref['fp_vs_labels'] \
        and tot['missed_human'] == ref['fn'], (tot, ref)
    (OUT / 'SUMMARY.json').write_text(json.dumps({'per_frame': summary, 'total': tot, 'files': files,
        'legend': {'red ring': 'v008 detection with no human label within 20 px (subject of tile)',
                   'blue ring': 'human label v008 missed (subject of tile)',
                   'green +': 'human female label', 'yellow dot': 'other v008 detection',
                   'overview': 'green + matched human, blue + missed human, yellow ring matched det, red ring unmatched det'},
        'crop': f'{WIN}x{WIN} px window, {SCALE}x upscale'}, indent=1))
    print(json.dumps({'total': tot, 'files': files}))


if __name__ == '__main__':
    main()
