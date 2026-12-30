#!/usr/bin/env python3
"""Female temporal-filtering pilot v002 (Crab_Cam_2_3, frames 20400-23999, ~2 min).

HANDOFF COPY: on the cluster, v002 reused v001's predictions and clips; this copy runs both stages itself.
Cluster-specific inputs to replace when running elsewhere: ROOT/VIDEO/OUT below; scripts/v008_pipeline.py
(p_model = model folder, outputs_to_arrays = sleap-nn output -> arrays); and the full-video v008
observations.parquet files read by load_parquet (male, and female at 0.2 for the baseline).

Changes from v001:
  - burrow labels used with NO shift (v001 estimated (-7,-9) px, visibly off the holes);
  - male rule = overlap with a male detection in >= 50% of real frames (claw recorded only);
  - motionless = >= 10 s within 4 px; the v001 appearance test rejected nothing, so it is only reported;
  - new review group: weak tracks (>= 5 s, < 25% of detections at/above 0.2).

Stages (run inside Slurm; see the job scripts next to this file):
  predict   GPU  v008 female models at peak threshold 0.05 on the window, 40-frame
                 chunks saved as npz; resumable; exit 75 = requeue same job.
  track     CPU  burrow alignment check, hysteresis tracking with gap bridging,
                 per-track flags (motion, appearance, burrow, male overlap),
                 review strips, answer-key prefill + clips.
Everything is written under OUT (paths below are the original cluster's; edit ROOT/VIDEO/OUT to run elsewhere). Production models,
labels and outputs are only read. All numeric choices below are pilot choices,
not calibrated values; they are recorded in SUMMARY.json.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path('/scratch/gpfs/WBIALEK/db8682/fiddler_crab_sleap')
sys.path.insert(0, str(ROOT / 'scripts'))
OUT = ROOT / 'checks/female_temporal_pilot_v002'

VIDEO_KEY = 'Crab_Cam_2_3'
VIDEO = ROOT / 'crab_vids/Crab_Cam_2_3.mp4'
START, STOP = 20400, 24000            # [START, STOP); START is a keyframe (GOP 30)
CHUNK = 40
FPS = 30000 / 1001
AK_FRAMES = (20928, 21600)            # answer-key frames (20928 = female val frame, not trained on)
AK_CONTEXT = 60                       # +-2 s of video around each answer-key frame

P = dict(
    low_threshold=0.05,               # inference peak threshold (detections kept if they extend a track)
    start_threshold=0.20,             # a track can only START from a detection at/above this (= production)
    link_radius_px=12.0,              # consecutive-frame link radius (= body_first_v001 max_body_displacement)
    gap_max_frames=10,                # bridge gaps of up to 10 missing frames (~0.33 s) ...
    gap_radius_growth_px=2.0,         # ... with radius 12 + 2*(gap-1) px, capped below
    gap_radius_cap_px=30.0,
    burrow_radius_px=25.0,            # a track 'at a burrow' if its last position is within this of a burrow
    burrow_gap_max_frames=300,        # crab may vanish into its burrow for up to 10 s and keep its ID
    contest_margin_px=2.0,            # link 'contested' if an alternative is within this margin (recorded only)
    static_min_duration_s=10.0,       # motion flag only for tracks lasting >= 10 s
    static_radius_px=4.0,             # ... whose real positions stay within 4 px (p95) of their median
    appearance_crop_px=32,            # appearance change: 32x32 grey crop at the track's median position,
    appearance_step_frames=30,        # sampled every 30 frames (keyframes), mean |difference| between samples
    background_points=400,            # noise floor from random spots with no detection within 40 px
    flicker_max_real=15,              # tracks with <= 15 real detections (0.5 s) are 'flicker'
    male_claw_score_min=0.5,          # 'confident claw': male Claw score >= 0.5 ...
    male_claw_dist_min_px=12.0,       # ... and Claw >= 12 px from Shell
    male_overlap_frac=0.5,            # female track overlaps a male in >= 50% of its real frames ->
    weak_min_duration_s=5.0,
    weak_frac_high=0.25,
    male_claw_frac=0.25,              # v002: recorded only (v001 split 'likely male' / 'male unclear' on this)
)


def log(*a):
    print(time.strftime('%Y-%m-%d %H:%M:%S'), *a, flush=True)


def atomic_json(path, obj):
    tmp = Path(str(path) + '.tmp')
    tmp.write_text(json.dumps(obj, indent=1, default=float))
    tmp.replace(path)


# ------------------------------------------------------------------ predict (GPU)

def stage_predict(budget_s=45 * 60):
    import v008_pipeline as vp
    from sleap_nn.inference.predictor import Predictor
    t0 = time.time()
    cdir = OUT / 'predict_chunks'
    cdir.mkdir(parents=True, exist_ok=True)
    todo = [s for s in range(START, STOP, CHUNK) if not (cdir / f'{s:06d}.npz').exists()]
    log('chunks to do:', len(todo))
    if todo:
        dirs = [str(vp.p_model('female', 'centroid')), str(vp.p_model('female', 'centered'))]
        pred = Predictor.from_model_paths(dirs, device='cuda', batch_size=1,
                                          peak_threshold=P['low_threshold'], max_instances=None,
                                          tracker_config=None, filter_config=None)
        for s in todo:
            if time.time() - t0 > budget_s:
                log('budget reached; requeue')
                return 75
            frames = list(range(s, min(s + CHUNK, STOP)))
            outs = pred.predict(str(VIDEO), frames=frames, make_labels=False, clean_empty_frames=False,
                                peak_threshold=P['low_threshold'], max_instances=None,
                                return_confmaps=False, return_crops=False)
            arr = vp.outputs_to_arrays(outs, 1)
            assert arr['frames_done'].tolist() == frames, (s, arr['frames_done'][:3])
            tmp = cdir / f'{s:06d}.tmp.npz'
            np.savez(tmp, **arr)
            tmp.replace(cdir / f'{s:06d}.npz')
            log('chunk', s, 'detections', len(arr['frame']))
    n = sum(len(np.load(cdir / f'{s:06d}.npz')['frame']) for s in range(START, STOP, CHUNK))
    atomic_json(OUT / 'PREDICT_COMPLETE.json', {'video': VIDEO_KEY, 'start': START, 'stop': STOP,
                                                'peak_threshold': P['low_threshold'], 'detections': n,
                                                'models': 'models/v008/female/{centroid,centered}/best.ckpt'})
    log('predict complete; detections', n)
    return 0


# ------------------------------------------------------------------ helpers (CPU)

class Frames:
    """Keyframe-exact random access with PyAV (pts = frame * 1001, time base 1/30000)."""

    def __init__(self, path):
        import av
        self.c = av.open(str(path))
        self.s = self.c.streams.video[0]
        self.s.thread_type = 'AUTO'
        assert self.s.time_base.numerator == 1 and self.s.time_base.denominator == 30000, self.s.time_base

    def rgb(self, f):
        assert f % 30 == 0, 'keyframe-aligned access only'
        self.c.seek(f * 1001, stream=self.s, backward=True, any_frame=False)
        for fr in self.c.decode(self.s):
            if fr.pts < f * 1001:
                continue
            assert fr.pts == f * 1001, (fr.pts, f)
            return fr.to_ndarray(format='rgb24')
        raise RuntimeError(f'frame {f} not decoded')


def load_low():
    cdir = OUT / 'predict_chunks'
    parts = [np.load(cdir / f'{s:06d}.npz') for s in range(START, STOP, CHUNK)]
    frame = np.concatenate([p['frame'] for p in parts])
    kp = np.concatenate([p['kp'][:, 0] for p in parts]).astype(float)
    cen = np.concatenate([p['cen'] for p in parts]).astype(float)
    sc = np.concatenate([p['cv'] for p in parts]).astype(float)
    ok = np.isfinite(kp).all(1)
    pos = np.where(ok[:, None], kp, cen)          # FBody if found, else the centroid
    return frame, pos, sc


def load_parquet(sex):
    import pyarrow.parquet as pq
    od = Path((ROOT / 'runs/v008/output_dir.txt').read_text().strip())
    t = pq.read_table(od / sex / f'{VIDEO_KEY}.{sex}.observations.parquet',
                      filters=[('frame', '>=', START), ('frame', '<', STOP)])
    return t.to_pandas()


def by_frame(frames, *arrays):
    out = {}
    order = np.argsort(frames, kind='stable')
    fr = frames[order]
    cuts = np.flatnonzero(np.diff(fr)) + 1
    for idx in np.split(order, cuts):
        if len(idx):
            out[int(frames[idx[0]])] = tuple(a[idx] for a in arrays)
    return out


# ------------------------------------------------------------------ burrows

def burrow_alignment(fr_reader):
    import cv2
    import sleap_io as sio
    L = sio.load_slp(str(ROOT / 'data/labels/burrows/BurrowLabels3.slp'), open_videos=False)
    lf = [x for x in L if x.frame_idx == 563][0]
    B = np.array([i.numpy()[0] for i in lf.user_instances], float)
    B = B[np.isfinite(B).all(1)]
    samples = [START, (START + STOP) // 2 // 30 * 30, (STOP - 30)]
    grays = [cv2.blur(cv2.cvtColor(fr_reader.rgb(f), cv2.COLOR_RGB2GRAY).astype(np.float32), (7, 7)) for f in samples]
    H, W = grays[0].shape

    def darkness(dx, dy):
        x = np.clip(np.round(B[:, 0] + dx).astype(int), 0, W - 1)
        y = np.clip(np.round(B[:, 1] + dy).astype(int), 0, H - 1)
        return float(np.mean([g[y, x].mean() for g in grays]))
    grid = {(dx, dy): darkness(dx, dy) for dx in range(-120, 121, 3) for dy in range(-120, 121, 3)}
    (bx, by), best = min(grid.items(), key=lambda kv: kv[1])
    fine = {(dx, dy): darkness(dx, dy) for dx in range(bx - 3, bx + 4) for dy in range(by - 3, by + 4)}
    (bx, by), best = min(fine.items(), key=lambda kv: kv[1])
    vals = np.array(list(grid.values()))
    z = float((vals.mean() - best) / vals.std())
    # per-burrow residual: darkest pixel within +-10 px of each shifted point (first sample)
    g = grays[0]
    res = []
    for x, y in B + [bx, by]:
        xi, yi = int(round(x)), int(round(y))
        if 10 <= xi < W - 10 and 10 <= yi < H - 10:
            w = g[yi - 10:yi + 11, xi - 10:xi + 11]
            j = np.unravel_index(np.argmin(w), w.shape)
            res.append(float(np.hypot(j[0] - 10, j[1] - 10)))
    accepted = z >= 4.0
    info = {'source': 'data/labels/burrows/BurrowLabels3.slp clip frame 563', 'n_burrows': int(len(B)),
            'shift_used_px': [0, 0], 'v001_rejected_shift_px': [int(bx), int(by)], 'darkness_at_shift': best, 'darkness_at_zero_shift': grid.get((0, 0)),
            'z_score_vs_all_shifts': z, 'median_residual_px': float(np.median(res)) if res else None,
            'accepted': True, 'z_score_zero_shift': float((vals.mean() - grid[(0, 0)]) / vals.std()),
            'rule': 'zero shift, confirmed by eye on burrows_overlay_zoom.jpg (v001)'}
    # overlay for visual check: one region at native scale + whole frame downscaled
    rgb = cv2.cvtColor(fr_reader.rgb(START), cv2.COLOR_RGB2BGR)
    for x, y in B:
        cv2.circle(rgb, (int(x), int(y)), 18, (0, 0, 255), 3)            # red: as labelled on the clip
    cv2.imwrite(str(OUT / 'burrows_overlay_full.jpg'), cv2.resize(rgb, (3840, 2160), interpolation=cv2.INTER_AREA),
                [cv2.IMWRITE_JPEG_QUALITY, 88])
    cx, cy = np.median(B, axis=0).astype(int)
    crop = rgb[max(cy - 540, 0):cy + 540, max(cx - 960, 0):cx + 960]
    cv2.imwrite(str(OUT / 'burrows_overlay_zoom.jpg'), crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return B, info


# ------------------------------------------------------------------ tracker

def track(det_by_frame, burrows, use_burrows):
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial import cKDTree
    btree = cKDTree(burrows) if (use_burrows and len(burrows)) else None
    tracks = []          # dict: id, frames[], pos[], score[], last_f, contested
    active = []
    BIG = 1e9
    for f in range(START, STOP):
        pos, sc = det_by_frame.get(f, (np.empty((0, 2)), np.empty(0)))
        keep_active = []
        for t in active:
            g = f - t['last_f']
            at_burrow = btree is not None and btree.query(t['pos'][-1])[0] <= P['burrow_radius_px']
            if g <= P['gap_max_frames'] + 1 or (at_burrow and g <= P['burrow_gap_max_frames'] + 1):
                keep_active.append(t)
        active = keep_active
        matched_d = set()
        if active and len(pos):
            last = np.array([t['pos'][-1] for t in active])
            d = np.linalg.norm(last[:, None] - pos[None], axis=-1)
            gaps = np.array([f - t['last_f'] for t in active])
            radius = np.minimum(P['link_radius_px'] + P['gap_radius_growth_px'] * (gaps - 1), P['gap_radius_cap_px'])
            long_gap = gaps > P['gap_max_frames'] + 1
            radius = np.where(long_gap, P['burrow_radius_px'], radius)
            cost = np.where(d <= radius[:, None], d, BIG)
            r, c = linear_sum_assignment(cost)
            for i, j in zip(r, c):
                if cost[i, j] >= BIG:
                    continue
                t = active[i]
                alt = np.sort(np.concatenate([cost[i, np.arange(len(pos)) != j], cost[np.arange(len(active)) != i, j]]))
                if len(alt) and alt[0] < BIG and alt[0] - cost[i, j] <= P['contest_margin_px']:
                    t['contested'] += 1
                if f - t['last_f'] > P['gap_max_frames'] + 1:
                    t['burrow_gaps'] += 1
                t['frames'].append(f)
                t['pos'].append(pos[j])
                t['score'].append(float(sc[j]))
                t['last_f'] = f
                matched_d.add(j)
        for j in range(len(pos)):
            if j not in matched_d and sc[j] >= P['start_threshold']:
                t = {'id': len(tracks), 'frames': [f], 'pos': [pos[j]], 'score': [float(sc[j])],
                     'last_f': f, 'contested': 0, 'burrow_gaps': 0}
                tracks.append(t)
                active.append(t)
    return tracks


def track_points(t):
    """Real detections plus linear interpolation over short gaps (kind='interp');
    long gaps (burrow) are left empty."""
    fr, pos, sc = np.array(t['frames']), np.array(t['pos']), np.array(t['score'])
    rows = []
    for k in range(len(fr)):
        rows.append((int(fr[k]), float(pos[k, 0]), float(pos[k, 1]), float(sc[k]), 'real'))
        if k + 1 < len(fr):
            g = fr[k + 1] - fr[k]
            if 1 < g <= P['gap_max_frames'] + 1:
                for m in range(1, g):
                    a = m / g
                    p = pos[k] * (1 - a) + pos[k + 1] * a
                    rows.append((int(fr[k] + m), float(p[0]), float(p[1]), float('nan'), 'interp'))
    return rows


# ------------------------------------------------------------------ stage: track (CPU)

def stage_track():
    import cv2
    import pandas as pd
    from scipy.spatial import cKDTree
    assert (OUT / 'PREDICT_COMPLETE.json').exists(), 'predict stage not complete'
    assert not (OUT / 'TRACK_COMPLETE.json').exists(), 'already done; refusing to overwrite'
    reader = Frames(VIDEO)
    summary = {'video': VIDEO_KEY, 'window': [START, STOP], 'seconds': (STOP - START) / FPS, 'params': P}

    # burrows
    burrows, binfo = burrow_alignment(reader)
    summary['burrow_alignment'] = binfo
    log('burrows', binfo)

    # detections
    f_low, p_low, s_low = load_low()
    det = by_frame(f_low, p_low, s_low)
    fem = load_parquet('female')
    mal = load_parquet('male')
    mal = mal[np.isfinite(mal['Shell_x'].values) & np.isfinite(mal['Shell_y'].values)].reset_index(drop=True)
    summary['detections'] = {'female_v008_threshold_0.2_per_frame': len(fem) / (STOP - START),
                             'female_low_threshold_0.05_per_frame': len(f_low) / (STOP - START),
                             'female_low_with_score_ge_0.2_per_frame': float((s_low >= .2).sum()) / (STOP - START),
                             'male_v008_per_frame': len(mal) / (STOP - START)}
    # baseline fragmentation (production tracker, threshold 0.2), same window
    base_len = fem.groupby('track_id').size().values if fem['track_id'].notna().any() else np.array([])
    male_by_f = by_frame(mal['frame'].values, mal[['Shell_x', 'Shell_y']].values.astype(float),
                         mal[['Claw_x', 'Claw_y']].values.astype(float), mal['Claw_score'].values.astype(float),
                         mal['instance_score'].values.astype(float))

    # male/female tolerance from data: nearest male Shell to each female detection (score >= 0.2)
    nn = []
    for f, (pos, sc) in det.items():
        if f in male_by_f and len(pos):
            d, _ = cKDTree(male_by_f[f][0]).query(pos[sc >= .2])
            nn.extend(d.tolist())
    nn = np.array(nn)
    hist, edges = np.histogram(nn, bins=np.arange(0, 81, 1))
    sm = np.convolve(hist, np.ones(3) / 3, mode='same')
    peak = int(np.argmax(sm[:16]))
    valley = peak + int(np.argmin(sm[peak:41]))
    tol = float(np.clip(valley + 0.5, 6, 30))
    summary['male_overlap_tolerance'] = {'nearest_male_distance_hist_1px_bins_0_80': hist.tolist(),
                                         'peak_px': peak, 'valley_px': valley, 'tolerance_px': tol,
                                         'rule': 'valley of the smoothed histogram after its first peak (<=15 px), clipped to [6,30] px'}
    log('male tolerance', tol, 'peak', peak, 'valley', valley)
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 3.5))
        ax.bar(edges[:-1], hist, width=1, align='edge', color='#888')
        ax.axvline(tol, color='r', label=f'tolerance {tol:.1f} px')
        ax.set_xlabel('distance from female detection to nearest male Shell (px)')
        ax.set_ylabel('female detections')
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUT / 'male_female_distance_hist.png', dpi=120)
    except Exception as e:  # plotting is optional
        log('plot failed', e)

    # tracking
    tracks = track(det, burrows, binfo['accepted'])
    log('tracks', len(tracks))

    # per-track position features
    btree = cKDTree(burrows)
    rows, pts = [], []
    for t in tracks:
        tp = track_points(t)
        pts.extend([(t['id'],) + r for r in tp])
        P_ = np.array(t['pos'])
        med = np.median(P_, axis=0)
        rad = float(np.quantile(np.linalg.norm(P_ - med, axis=1), .95))
        dur = (t['frames'][-1] - t['frames'][0] + 1) / FPS
        # male overlap
        ov = cl = 0
        for f, p in zip(t['frames'], P_):
            if f in male_by_f:
                sh, claw, cs, _ = male_by_f[f]
                d = np.linalg.norm(sh - p, axis=1)
                k = int(np.argmin(d))
                if d[k] <= tol:
                    ov += 1
                    if cs[k] >= P['male_claw_score_min'] and np.linalg.norm(claw[k] - sh[k]) >= P['male_claw_dist_min_px']:
                        cl += 1
        n = len(t['frames'])
        rows.append({'track': t['id'], 'start': t['frames'][0], 'end': t['frames'][-1], 'duration_s': dur,
                     'n_real': n, 'n_interp': sum(1 for r in tp if r[4] == 'interp'),
                     'n_burrow_gap_links': t['burrow_gaps'], 'contested_links': t['contested'],
                     'max_score': max(t['score']), 'median_score': float(np.median(t['score'])),
                     'frac_score_ge_0.2': float(np.mean(np.array(t['score']) >= .2)),
                     'median_x': med[0], 'median_y': med[1], 'radius_p95_px': rad,
                     'path_px': float(np.linalg.norm(np.diff(P_, axis=0), axis=1).sum()) if n > 1 else 0.0,
                     'dist_nearest_burrow_px': float(btree.query(med)[0]),
                     'male_overlap_frac': ov / n, 'male_claw_frac': cl / n})
    T = pd.DataFrame(rows)

    # appearance change at keyframes (one decode per keyframe)
    kf = list(range(START, STOP, P['appearance_step_frames']))
    rng = np.random.default_rng(0)
    alldet = np.concatenate([p_low, mal[['Shell_x', 'Shell_y']].values.astype(float)])
    alldet = alldet[np.isfinite(alldet).all(1)]
    dtree = cKDTree(alldet)
    bg = []
    while len(bg) < P['background_points']:
        q = rng.uniform([100, 100], [7580, 4220])
        if dtree.query(q)[0] > 40:
            bg.append(q)
    bg = np.array(bg)
    long_ix = T.index[T['duration_s'] >= 2.0].tolist()
    # strip candidates (decided before decoding; appearance only adds information)
    T['flicker'] = T['n_real'] <= P['flicker_max_real']
    T['static_position'] = (T['duration_s'] >= P['static_min_duration_s']) & (T['radius_p95_px'] <= P['static_radius_px'])
    T['male_overlap'] = T['male_overlap_frac'] >= P['male_overlap_frac']
    T['motionless'] = T['static_position'] & ~T['male_overlap']
    T['weak'] = ((T['duration_s'] >= P['weak_min_duration_s']) & (T['frac_score_ge_0.2'] < P['weak_frac_high'])
                 & ~T['male_overlap'] & ~T['motionless'])
    T['at_burrow'] = T['dist_nearest_burrow_px'] <= P['burrow_radius_px']
    cand = T.index[(T['motionless'] | T['weak'] | T['male_overlap']) & ~T['flicker']].tolist()
    pts_df = pd.DataFrame(pts, columns=['track', 'frame', 'x', 'y', 'score', 'kind'])
    kfp = pts_df[pts_df['frame'] % 30 == 0]
    pos_lookup = {(int(r.track), int(r.frame)): (r.x, r.y) for r in kfp.itertuples()}
    strip_req = {}
    for i in cand:
        t = tracks[int(T.at[i, 'track'])]
        fr_k = [f for f in kf if t['frames'][0] <= f <= t['frames'][-1]]
        if not fr_k:
            continue
        sel = [fr_k[int(round(q))] for q in np.linspace(0, len(fr_k) - 1, min(8, len(fr_k)))]
        for f in sel:
            strip_req.setdefault(f, []).append(i)
    A = {i: [] for i in long_ix}
    BG = [[] for _ in bg]
    S = {}
    h = P['appearance_crop_px'] // 2
    prev_a = {}
    prev_bg = [None] * len(bg)
    for f in kf:
        rgb = reader.rgb(f)
        g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        for i in long_ix:
            if T.at[i, 'start'] <= f <= T.at[i, 'end']:
                x, y = int(T.at[i, 'median_x']), int(T.at[i, 'median_y'])
                c = g[max(y - h, 0):y + h, max(x - h, 0):x + h]
                if i in prev_a and prev_a[i].shape == c.shape:
                    A[i].append(float(np.abs(c - prev_a[i]).mean()))
                prev_a[i] = c
        for k, (x, y) in enumerate(bg.astype(int)):
            c = g[y - h:y + h, x - h:x + h]
            if prev_bg[k] is not None:
                BG[k].append(float(np.abs(c - prev_bg[k]).mean()))
            prev_bg[k] = c
        for i in strip_req.get(f, []):
            tid = int(T.at[i, 'track'])
            xy = pos_lookup.get((tid, f))
            S[(i, f)] = crop_tile(rgb, xy if xy else (T.at[i, 'median_x'], T.at[i, 'median_y']),
                                  xy is not None, male_by_f.get(f), f)
        log('keyframe', f)
    bg_vals = np.array([np.median(v) for v in BG if v])
    floor = float(np.quantile(bg_vals, .90))
    T['appearance_change'] = [float(np.median(A[i])) if i in A and A[i] else np.nan for i in T.index]
    summary['appearance'] = {'background_median_change_p50': float(np.median(bg_vals)),
                             'background_p90_used_as_floor': floor,
                             'rule': 'static_appearance if the track spot changes no more than 90% of empty background spots'}
    T.to_csv(OUT / 'tracks.csv', index=False)
    pts_df.to_csv(OUT / 'track_points.csv.gz', index=False)

    # review sheets
    sheet_files = {}
    groups = {k: T.index[T[c] & ~T['flicker']].tolist() for k, c in
              (('motionless', 'motionless'), ('weak', 'weak'), ('male', 'male_overlap'))}
    calls = [{'group': k, 'sheet': f'{k}_{n // 12 + 1:02d}.jpg', 'row': n % 12 + 1, 'track': int(T.at[i, 'track']),
              'duration_s': round(T.at[i, 'duration_s'], 1), 'your_call': '', 'notes': ''}
             for k, idx in groups.items() for n, i in enumerate(idx)]
    pd.DataFrame(calls).to_csv(OUT / 'review_calls.csv', index=False)
    for name, idx in groups.items():
        sheet_files[name] = write_sheets(name, idx, T, S, kf)

    # fragmentation comparison
    L = T['n_real'].values
    tot = L.sum()
    summary['tracks'] = {
        'pilot_tracks': int(len(T)),
        'pilot_median_real_detections': float(np.median(L)),
        'pilot_share_of_real_detections_in_tracks_ge_1s': float(L[T['duration_s'] >= 1].sum() / tot),
        'pilot_share_ge_10s': float(L[T['duration_s'] >= 10].sum() / tot),
        'pilot_interpolated_points': int(T['n_interp'].sum()),
        'pilot_burrow_gap_links': int(T['n_burrow_gap_links'].sum()),
        'baseline_tracklets_in_window': int(len(base_len)),
        'baseline_median_length': float(np.median(base_len)) if len(base_len) else None,
        'baseline_share_in_tracklets_ge_30_frames': float(base_len[base_len >= 30].sum() / base_len.sum()) if len(base_len) else None,
        'baseline_share_ge_300_frames': float(base_len[base_len >= 300].sum() / base_len.sum()) if len(base_len) else None,
        'flag_counts': {k: int(T[k].sum()) for k in ['flicker', 'motionless', 'weak', 'male_overlap', 'at_burrow']},
        'flagged_at_burrow': {k: int((T[k] & T['at_burrow']).sum()) for k in ['motionless', 'weak', 'male_overlap']},
    }
    summary['review_sheets'] = sheet_files

    # answer-key prefill and clips
    pre = {}
    for f in AK_FRAMES:
        pos, sc = det.get(f, (np.empty((0, 2)), np.empty(0)))
        m = mal[mal['frame'] == f]
        bf = fem[fem['frame'] == f]
        pre[f] = {'female_low': [[float(x), float(y), float(s)] for (x, y), s in zip(pos, sc)],
                  'female_baseline': bf[['FBody_x', 'FBody_y', 'instance_score']].astype(float).values.tolist(),
                  'male_baseline': m[['Shell_x', 'Shell_y', 'instance_score']].astype(float).values.tolist(),
                  'pilot_points': pts_df[pts_df['frame'] == f][['track', 'x', 'y', 'kind']].values.tolist()}
    atomic_json(OUT / 'answer_key_prefill.json', pre)
    summary['answer_key'] = make_clips()
    atomic_json(OUT / 'SUMMARY.json', summary)
    atomic_json(OUT / 'TRACK_COMPLETE.json', {'ok': True, 'tracks': int(len(T))})
    log('done', json.dumps(summary['tracks']))
    return 0


def crop_tile(rgb, xy, real, males, f, win=96, scale=2):
    import cv2
    x, y = float(xy[0]), float(xy[1])
    H, W = rgb.shape[:2]
    x0, y0 = int(round(x)) - win // 2, int(round(y)) - win // 2
    c = np.full((win, win, 3), 40, np.uint8)
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x0 + win, W), min(y0 + win, H)
    c[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = rgb[sy0:sy1, sx0:sx1]
    t = cv2.cvtColor(cv2.resize(c, (win * scale, win * scale), interpolation=cv2.INTER_CUBIC), cv2.COLOR_RGB2BGR)
    if males is not None:
        sh, claw, cs, _ = males
        for (mx, my), (kx, ky), s in zip(sh, claw, cs):
            if x0 <= mx < x0 + win and y0 <= my < y0 + win:
                cv2.drawMarker(t, (int((mx - x0) * scale), int((my - y0) * scale)), (255, 160, 0), cv2.MARKER_TILTED_CROSS, 14, 2)
                if np.isfinite(kx) and s >= 0.5:
                    cv2.line(t, (int((mx - x0) * scale), int((my - y0) * scale)),
                             (int((kx - x0) * scale), int((ky - y0) * scale)), (255, 160, 0), 1)
    cv2.circle(t, (int((x - x0) * scale), int((y - y0) * scale)), 22, (0, 0, 255) if real else (0, 200, 255), 2)
    cv2.putText(t, f'{(f - START) / FPS:5.1f}s', (4, win * scale - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return t


def write_sheets(name, idx, T, S, kf, per_sheet=12, cols=8):
    import cv2
    files = []
    tile = 192
    lab_w = 260
    for s in range(0, len(idx), per_sheet):
        part = idx[s:s + per_sheet]
        sheet = np.full((len(part) * (tile + 4), lab_w + cols * (tile + 4), 3), 25, np.uint8)
        for r, i in enumerate(part):
            y = r * (tile + 4)
            row = T.loc[i]
            lines = [f'track {int(row.track)}', f'{row.duration_s:.0f}s  real {int(row.n_real)}',
                     f'move p95 {row.radius_p95_px:.1f}px', f'appear {row.appearance_change:.1f}',
                     f'score med {row.median_score:.2f}', f'male ov {row.male_overlap_frac:.2f}',
                     f'claw {row.male_claw_frac:.2f}', f'burrow {row.dist_nearest_burrow_px:.0f}px']
            for k, ln in enumerate(lines):
                cv2.putText(sheet, ln, (6, y + 22 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
            tiles = [S[(i, f)] for f in kf if (i, f) in S]
            for c, t in enumerate(tiles[:cols]):
                x = lab_w + c * (tile + 4)
                sheet[y:y + tile, x:x + tile] = t
        p = OUT / 'review' / f'{name}_{s // per_sheet + 1:02d}.jpg'
        p.parent.mkdir(exist_ok=True)
        cv2.imwrite(str(p), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
        files.append(str(p.relative_to(OUT)))
    return files


def make_clips():
    """Stream-copy +-2 s around each answer-key frame (keyframe-aligned start, no re-encode)
    and verify every packet (size + md5) against the source."""
    d = OUT / 'answer_key'
    d.mkdir(exist_ok=True)
    out = {}
    for f in AK_FRAMES:
        k = (f - AK_CONTEXT) // 30 * 30
        e = f + AK_CONTEXT
        n = e - k + 1
        clip = d / f'{VIDEO_KEY}.frames_{k:06d}_{e:06d}.mp4'
        subprocess.run(['ffmpeg', '-v', 'error', '-noaccurate_seek', '-ss', f'{(k + 0.5) * 1001 / 30000:.6f}',
                        '-i', str(VIDEO), '-map', '0:v:0', '-c', 'copy', '-tag:v', 'hvc1', '-an',
                        '-frames:v', str(n), '-avoid_negative_ts', 'make_zero', str(clip)], check=True)

        def pk(path, extra):
            r = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0'] + extra +
                               ['-show_entries', 'packet=pts,size,flags,data_hash', '-show_data_hash', 'md5',
                                '-of', 'csv=p=0', str(path)], check=True, capture_output=True, text=True)
            return [ln.split(',') for ln in r.stdout.strip().splitlines()]
        a = [r for r in pk(VIDEO, ['-read_intervals', f'{(k - 0.5) * 1001 / 30000:.6f}%+{n / FPS + 1:.3f}'])
             if k <= int(r[0]) // 1001 <= e]
        b = pk(clip, [])
        same = [(x[1], x[3]) for x in a] == [(x[1], x[3]) for x in b]
        assert same and len(b) == n and 'D' not in ''.join(x[2] for x in b) and int(b[0][0]) == 0, (f, len(a), len(b))
        out[f] = {'clip': str(clip.relative_to(OUT)), 'first_frame': k, 'last_frame': e,
                  'labeled_frame_index_in_clip': f - k, 'packets_identical_to_source': True}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['predict', 'track'])
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    sys.exit(stage_predict() if a.stage == 'predict' else stage_track())


if __name__ == '__main__':
    main()
