#!/usr/bin/env python3
"""v008 held-out validation (read-only with respect to models, labels and outputs).

For each sex, runs the v008 models and the previous production models
(v007_19f male / female_v002 female) on the 4 v008 validation frames, then
scores the predictions against:
  * v008_val        -- data/labels/v008/<sex>/val.slp (revised human clip frames
                       + VLM-labelled Cam2_2/Cam2_3 frames), all 4 frames;
  * human_original  -- the untouched human labels on the 2 clip val frames.

Detection: body point (Shell / FBody), maximum-cardinality one-to-one matching
within radius r then minimum total distance (female_workflow.matched_distances
semantics), r in 5/10/20/50 px; 20 px is primary. Inference settings match the
v008 pipeline: native resolution, batch 1, peak threshold 0.2, no instance cap.
Male pose: per-node error / PCK for body-matched pairs at 20 px.
Writes only into checks/v008_validation/.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path('/scratch/gpfs/WBIALEK/db8682/fiddler_crab_sleap')
sys.path.insert(0, str(ROOT / 'scripts'))
import v008_pipeline as vp  # noqa: E402  (SMOKE unset -> real paths)
from female_workflow import matched_distances  # noqa: E402

OUT = ROOT / 'checks/v008_validation'
RADII = (5, 10, 20, 50)
PRIMARY = 20
MODELS = {
    'v008': {s: [str(vp.p_model(s, 'centroid')), str(vp.p_model(s, 'centered'))] for s in vp.SEXES},
    'previous': {s: [str(ROOT / p) for p in vp.REF_MODELS[s]] for s in vp.SEXES},
}
HUMAN = {'male': ('danlabels.v007.slp', (84, 1359)),
         'female': ('data/labels/Female_data/female_labels.v002.slp', (481, 1252))}


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def truth_from(path, keep):
    """{(vkey, frame): array (n, nodes, 2)} of user instances (invisible -> NaN)."""
    import sleap_io as sio
    L = sio.load_slp(str(ROOT / path), open_videos=False)
    n = len(L.skeletons[0].nodes)
    out = {}
    for lf in L:
        key = (vp.vkey(lf.video.filename), int(lf.frame_idx))
        if keep(key):
            arr = [vp.inst_xy(i, n) for i in lf.user_instances]
            out[key] = np.array(arr, dtype=float).reshape(-1, n, 2)
    return out, list(L.skeletons[0].node_names)


def predict(sex, model_key, frames_by_video):
    from sleap_nn.inference.predictor import Predictor
    import torch
    dirs = MODELS[model_key][sex]
    for d in dirs:
        assert (Path(d) / 'best.ckpt').is_file() or model_key == 'previous', d
    pred = Predictor.from_model_paths(dirs, device='cuda', batch_size=1,
                                      peak_threshold=vp.PEAK_THRESHOLD, max_instances=None,
                                      tracker_config=None, filter_config=None)
    n = len(vp.skeleton_nodes(sex))
    res = {}
    for vk, frames in sorted(frames_by_video.items()):
        outs = pred.predict(str(ROOT / vp.VIDEOS[vk]), frames=sorted(frames), make_labels=False,
                            clean_empty_frames=False, peak_threshold=vp.PEAK_THRESHOLD,
                            max_instances=None, return_confmaps=False, return_crops=False)
        arr = vp.outputs_to_arrays(outs, n)
        assert sorted(arr['frames_done'].tolist()) == sorted(frames), (vk, arr['frames_done'], frames)
        np.savez(OUT / f'predictions_{sex}_{model_key}_{vk}.npz', **arr)
        for f in frames:
            m = arr['frame'] == f
            res[(vk, f)] = {'kp': arr['kp'][m].astype(float), 'score': arr['score'][m].astype(float)}
            log(sex, model_key, vk, f, 'predictions', int(m.sum()))
    del pred
    torch.cuda.empty_cache()
    return res


def match_pairs(truth_xy, pred_xy, radius):
    """Same objective as female_workflow.matched_distances, returning index pairs."""
    from scipy.optimize import linear_sum_assignment
    m, n = len(truth_xy), len(pred_xy)
    if not m or not n:
        return np.empty(0, int), np.empty(0, int)
    d = np.linalg.norm(truth_xy[:, None] - pred_xy[None], axis=-1)
    penalty = (max(m, n) + 1) * (radius + 1)
    cost = np.full((m, n + m), penalty)
    cost[:, :n] = np.where(d <= radius, d, 2 * penalty)
    r, c = linear_sum_assignment(cost)
    k = c < n
    r, c = r[k], c[k]
    ref = matched_distances(truth_xy, pred_xy, radius)
    assert np.isclose(np.sort(d[r, c]).sum(), np.sort(ref).sum()) and len(ref) == len(r)
    return r, c


def score(truth, preds, keys, node_names, pose):
    out = {'frames': [list(k) for k in keys]}
    n_truth = n_pred = 0
    dists = {r: [] for r in RADII}
    node_err = {nm: [] for nm in node_names}
    node_missing = {nm: 0 for nm in node_names}
    truth_no_body = 0
    for k in keys:
        T, P = truth[k], preds[k]['kp']
        tb_ok = np.isfinite(T[:, 0]).all(1)
        pb_ok = np.isfinite(P[:, 0]).all(1) if len(P) else np.zeros(0, bool)
        truth_no_body += int((~tb_ok).sum())
        Tv, Pv = T[tb_ok], P[pb_ok]
        n_truth += len(Tv)          # truth without a body point cannot be scored
        n_pred += len(P)            # predictions without a body point still count
        for r in RADII:
            ri, ci = match_pairs(Tv[:, 0], Pv[:, 0], r)
            dists[r].extend(np.linalg.norm(Tv[ri, 0] - Pv[ci, 0], axis=1).tolist())
            if pose and r == PRIMARY:
                for j, nm in enumerate(node_names):
                    t, p = Tv[ri, j], Pv[ci, j]
                    vis = np.isfinite(t).all(1)
                    pv = np.isfinite(p).all(1)
                    node_missing[nm] += int((vis & ~pv).sum())
                    node_err[nm].extend(np.linalg.norm(t[vis & pv] - p[vis & pv], axis=1).tolist())
                    node_err[nm].extend([np.inf] * int((vis & ~pv).sum()))
    out['truth_instances_scored'] = n_truth
    out['truth_instances_without_body_point'] = truth_no_body
    out['predictions'] = n_pred
    out['by_radius'] = {}
    for r in RADII:
        tp = len(dists[r])
        e = np.array(dists[r])
        out['by_radius'][r] = {
            'tp': tp, 'fp_vs_labels': n_pred - tp, 'fn': n_truth - tp,
            'precision': tp / n_pred if n_pred else None,
            'recall': tp / n_truth if n_truth else None,
            'f1': 2 * tp / (n_truth + n_pred) if n_truth + n_pred else None,
            'body_err_median_px': float(np.median(e)) if tp else None,
            'body_err_p90_px': float(np.quantile(e, .9)) if tp else None}
    if pose:
        out['nodes_at_20px_body_matches'] = {}
        for nm in node_names:
            e = np.array(node_err[nm])
            fin = e[np.isfinite(e)]
            out['nodes_at_20px_body_matches'][nm] = {
                'labelled_in_matched': int(len(e)), 'predicted_missing': node_missing[nm],
                'median_px': float(np.median(fin)) if len(fin) else None,
                'p90_px': float(np.quantile(fin, .9)) if len(fin) else None,
                'pck5': float((e <= 5).mean()) if len(e) else None,
                'pck10': float((e <= 10).mean()) if len(e) else None,
                'pck20': float((e <= 20).mean()) if len(e) else None}
    return out


def main():
    OUT.mkdir(exist_ok=True)
    final = OUT / 'VALIDATION_v008.json'
    assert not final.exists(), 'already published; refusing to overwrite'
    results = {'settings': {'radii_px': RADII, 'primary_radius_px': PRIMARY,
                            'peak_threshold': vp.PEAK_THRESHOLD, 'models': MODELS,
                            'ckpt': 'best.ckpt (sleap-nn default)'}, 'results': {}}
    for sex in vp.SEXES:
        val_keys = sorted(vp.VAL[sex])
        truth_v8, nodes = truth_from(f'data/labels/v008/{sex}/val.slp', lambda k: k in vp.VAL[sex])
        assert sorted(truth_v8) == val_keys, (sorted(truth_v8), val_keys)
        hpath, hframes = HUMAN[sex]
        truth_h, nodes_h = truth_from(hpath, lambda k: k[0] == 'clip' and k[1] in hframes)
        assert nodes_h == nodes and sorted(truth_h) == [('clip', f) for f in sorted(hframes)]
        frames_by_video = {}
        for vk, f in val_keys:
            frames_by_video.setdefault(vk, []).append(f)
        pose = len(nodes) > 1
        for mk in ('v008', 'previous'):
            preds = predict(sex, mk, frames_by_video)
            groups = {'v008_val/all4': (truth_v8, val_keys),
                      'v008_val/clip2': (truth_v8, [k for k in val_keys if k[0] == 'clip']),
                      'v008_val/vlm2': (truth_v8, [k for k in val_keys if k[0] != 'clip']),
                      'human_original/clip2': (truth_h, sorted(truth_h))}
            for k in val_keys:
                groups[f'v008_val/{k[0]}_{k[1]}'] = (truth_v8, [k])
            for g, (T, keys) in groups.items():
                results['results'][f'{sex}/{mk}/{g}'] = score(T, preds, keys, nodes, pose)
                r = results['results'][f'{sex}/{mk}/{g}']['by_radius'][PRIMARY]
                log(sex, mk, g, 'P=%.3f R=%.3f F1=%.3f' % (r['precision'] or 0, r['recall'] or 0, r['f1'] or 0))
    tmp = final.with_suffix('.tmp')
    tmp.write_text(json.dumps(results, indent=1, default=float))
    tmp.replace(final)
    log('wrote', final)


if __name__ == '__main__':
    main()
