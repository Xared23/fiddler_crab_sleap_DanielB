#!/usr/bin/env python3
"""v008: retrain male + female top-down models on human + VLM labels (v003),
predict both full videos, conservative tracklets, timestamped output folder.

Stages (each run inside Slurm by jobs/v008/*.sh):
  prepare                      CPU  train/val SLPs, configs, output folder
  (training uses scripts/gputest_train.py with configs/v008/<sex>_<role>.yaml)
  predict  --sex S --video V   GPU  40-frame chunks -> npz; exit 75 = requeue
  finalize --sex S --video V   CPU  tracking + pose/centroid SLPs + parquet
  smoke                        GPU  every stage in miniature (checks/v008_smoke)
Environment SMOKE=1 redirects every path to checks/v008_smoke/.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path('/scratch/gpfs/WBIALEK/db8682/fiddler_crab_sleap')
sys.path.insert(0, str(ROOT / 'scripts'))

SEXES = ('male', 'female')
VIDEOS = {'clip': 'clip_cam2_8k.mp4', 'Crab_Cam_2_2': 'crab_vids/Crab_Cam_2_2.mp4',
          'Crab_Cam_2_3': 'crab_vids/Crab_Cam_2_3.mp4'}
PRED_VIDEOS = ('Crab_Cam_2_2', 'Crab_Cam_2_3')
LABELS = {
    'male': ['data/labels/male_vlm/danlabels.v007.vlm_revised_v003.slp',
             'data/labels/male_vlm/male_vlm_new_v003.slp'],
    'female': ['data/labels/female_vlm/female_labels.v002.vlm_revised_v003.slp',
               'data/labels/female_vlm/female_vlm_new_v003.slp'],
}
# Validation frames: the original human held-out frames + 1 VLM frame per video.
VAL = {'male': {('clip', 84), ('clip', 1359), ('Crab_Cam_2_2', 20928), ('Crab_Cam_2_3', 10560)},
       'female': {('clip', 481), ('clip', 1252), ('Crab_Cam_2_2', 14400), ('Crab_Cam_2_3', 20928)}}
BASE_CFG = {('male', 'centroid'): 'configs/v007_19f/centroid.yaml',
            ('male', 'centered'): 'configs/v007_19f/centered.yaml',
            ('female', 'centroid'): 'configs/female_v002/centroid.yaml',
            ('female', 'centered'): 'configs/female_v002/centered.yaml'}
EPOCHS = 75
CHUNK = 40
PEAK_THRESHOLD = 0.2
HOP_BUDGET_S = 40 * 60
TRACKER_CFG = 'configs/tracking/body_first_v001.yaml'
# Existing trained models (VLM review v001), used only by the smoke test's predict step.
REF_MODELS = {'male': ['models/v007_19f/pauses/step_00021212/centroid_best',
                       'models/v007_19f/pauses/step_00021212/centered_best'],
              'female': ['models/female_v002/selected/centroid',
                         'models/female_v002/selected/centered']}

SMOKE = os.environ.get('SMOKE') == '1'
W = ROOT / 'checks/v008_smoke' if SMOKE else ROOT   # writable base


def p_data(sex):
    return W / 'data/labels/v008' / sex


def p_cfg(sex, role):
    return W / 'configs/v008' / f'{sex}_{role}.yaml'


def p_model(sex, role):
    return W / 'models/v008' / sex / role


def p_pred(sex, vk):
    return W / 'predictions/v008' / sex / vk


def p_state():
    return W / 'runs/v008'


def log(*a):
    print(time.strftime('%Y-%m-%d %H:%M:%S'), *a, flush=True)


def vkey(fn):
    s = Path(fn).stem
    return 'clip' if s.startswith('clip') else s


def atomic_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=1, default=float))
    tmp.replace(path)


def output_dir():
    return Path((p_state() / 'output_dir.txt').read_text().strip())


# ----------------------------------------------------------------- prepare

def inst_xy(inst, n):
    pts = inst.points
    xy = np.array(pts['xy'], dtype=float).reshape(n, 2)
    vis = np.array(pts['visible'], dtype=bool).reshape(n)
    xy[~vis] = np.nan
    return xy


def stage_prepare():
    import sleap_io as sio
    from omegaconf import OmegaConf
    p_state().mkdir(parents=True, exist_ok=True)
    summary = {}
    for sex in SEXES:
        skel, frames = None, {}
        for rel in LABELS[sex]:
            labels = sio.load_slp(str(ROOT / rel), open_videos=False)
            if skel is None:
                skel = labels.skeletons[0]
            nodes = list(skel.node_names)
            assert list(labels.skeletons[0].node_names) == nodes, rel
            for lf in labels.labeled_frames:
                users = list(lf.user_instances)
                if not users:
                    continue
                key = (vkey(lf.video.filename), int(lf.frame_idx))
                assert key not in frames, f'duplicate frame {key}'
                xys = [inst_xy(u, len(nodes)) for u in users]
                frames[key] = [xy for xy in xys if np.isfinite(xy).all(axis=1).any()]
        videos = {vk: sio.Video(filename=str(ROOT / VIDEOS[vk]), open_backend=False)
                  for vk in sorted({k[0] for k in frames})}
        assert VAL[sex] <= set(frames), f'{sex}: validation frames missing {VAL[sex] - set(frames)}'
        out = p_data(sex)
        out.mkdir(parents=True, exist_ok=True)
        counts = {}
        for split in ('train', 'val'):
            keys = sorted(k for k in frames if (k in VAL[sex]) == (split == 'val'))
            lfs = [sio.LabeledFrame(video=videos[vk], frame_idx=fr,
                                    instances=[sio.Instance.from_numpy(xy, skeleton=skel) for xy in frames[(vk, fr)]])
                   for vk, fr in keys]
            lab = sio.Labels(labeled_frames=lfs, videos=list(videos.values()), skeletons=[skel])
            target = out / f'{split}.slp'
            if target.exists():
                target.unlink()
            lab.save(str(target), embed=False)
            check = sio.load_slp(str(target), open_videos=False)
            assert len(check.labeled_frames) == len(keys)
            counts[split] = {'frames': len(keys), 'instances': sum(len(frames[k]) for k in keys),
                             'frame_keys': [list(k) for k in keys]}
        summary[sex] = counts
        log('DATASET', sex, {s: (c['frames'], c['instances']) for s, c in counts.items()})
        for role in ('centroid', 'centered'):
            cfg = OmegaConf.load(ROOT / BASE_CFG[(sex, role)])
            cfg.data_config.train_labels_path = [str(out / 'train.slp')]
            cfg.data_config.val_labels_path = [str(out / 'val.slp')]
            cfg.trainer_config.max_epochs = 1 if SMOKE else EPOCHS
            if SMOKE:
                cfg.trainer_config.train_steps_per_epoch = 2
                cfg.trainer_config.min_train_steps_per_epoch = 2
            cfg.trainer_config.early_stopping.stop_training_on_plateau = False
            cfg.trainer_config.ckpt_dir = str(p_model(sex, role).parent)
            cfg.trainer_config.run_name = role
            cfg.trainer_config.resume_ckpt_path = None
            cfg.trainer_config.wandb.name = f'v008_{sex}_{role}'
            cfg.description = (f'v008 {sex} {role}: human + VLM v003 labels; {EPOCHS} epochs; '
                               'fresh weights; early stopping off')
            p_cfg(sex, role).parent.mkdir(parents=True, exist_ok=True)
            OmegaConf.save(cfg, p_cfg(sex, role))
    # timestamped output folder (created once; reused if the job is rerun)
    marker = p_state() / 'output_dir.txt'
    if not marker.exists():
        stamp = datetime.now(timezone.utc).strftime('%y%m%d_%H%M')
        od = W / f'outputs_v008_{stamp}'
        od.mkdir(parents=True, exist_ok=False)
        marker.write_text(str(od) + '\n')
    od = output_dir()
    for sex in SEXES:
        (od / sex).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / 'scripts/v008_load_dataframe.py', od / 'load_dataframe.py')
    shutil.copyfile(ROOT / 'scripts/v008_output_README.md', od / 'README.md')
    atomic_json(od / 'DATASETS.json', summary)
    atomic_json(p_state() / 'PREPARE_COMPLETE.json', {'datasets': summary, 'output_dir': str(od)})
    log('PREPARE_COMPLETE', od)
    return 0


# ----------------------------------------------------------------- predict

def outputs_to_arrays(outs, n_nodes):
    """List[Outputs] -> per-frame arrays (frame, kp, pv, cen, cv, score).

    n_nodes comes from the skeleton: when no frame in a batch has a detection,
    sleap-nn returns an all-NaN placeholder whose node axis is NOT the skeleton
    size (topdown.py _infer_n_nodes), so the output shape cannot be trusted."""
    rows = {k: [] for k in ('frame', 'kp', 'pv', 'cen', 'cv', 'score')}
    frames_seen = []

    def npy(t):
        return None if t is None else t.detach().cpu().numpy()
    for o in outs:
        fi = npy(o.frame_indices)
        if fi is None:
            continue
        kp, pv = npy(o.pred_keypoints), npy(o.pred_peak_values)
        cen, cv = npy(o.pred_centroids), npy(o.pred_centroid_values)
        sc, valid = npy(o.instance_scores), npy(o.instance_valid)
        for b in range(len(fi)):
            frames_seen.append(int(fi[b]))
            if kp is None or cen is None:
                continue
            ok = np.isfinite(cen[b]).all(axis=-1)
            if valid is not None:
                ok &= valid[b].astype(bool)
            if ok.any():
                assert kp.shape[2] == n_nodes and pv.shape[2] == n_nodes, (kp.shape, pv.shape, n_nodes)
            for i in np.flatnonzero(ok):
                rows['frame'].append(int(fi[b]))
                rows['kp'].append(kp[b, i])
                rows['pv'].append(pv[b, i])
                rows['cen'].append(cen[b, i])
                rows['cv'].append(cv[b, i] if cv is not None else np.nan)
                rows['score'].append(sc[b, i] if sc is not None else np.nan)
    arr = {'frame': np.array(rows['frame'], dtype=np.int64),
           'kp': np.array(rows['kp'], dtype=np.float32).reshape(-1, n_nodes, 2),
           'pv': np.array(rows['pv'], dtype=np.float32).reshape(-1, n_nodes),
           'cen': np.array(rows['cen'], dtype=np.float32).reshape(-1, 2),
           'cv': np.array(rows['cv'], dtype=np.float32),
           'score': np.array(rows['score'], dtype=np.float32),
           'frames_done': np.array(sorted(set(frames_seen)), dtype=np.int64)}
    return arr


def model_dirs(sex):
    # The smoke test's 2-step models detect nothing, which would leave predict,
    # the array/Labels cross-check and the tracker untested. The smoke test
    # therefore predicts with the existing trained models (same skeletons).
    if SMOKE:
        return [ROOT / p for p in REF_MODELS[sex]]
    return [p_model(sex, 'centroid'), p_model(sex, 'centered')]


def skeleton_nodes(sex):
    import sleap_io as sio
    return list(sio.load_slp(str(p_data(sex) / 'val.slp'), open_videos=False).skeletons[0].node_names)


def load_predictor(sex):
    from sleap_nn.inference.predictor import Predictor
    dirs = model_dirs(sex)
    for d in dirs:
        assert d.is_dir(), f'missing model dir {d}'
        if not SMOKE:
            assert (d / 'best.ckpt').is_file(), f'missing {d}/best.ckpt'
    return Predictor.from_model_paths([str(d) for d in dirs], device='cuda', batch_size=1,
                                      peak_threshold=PEAK_THRESHOLD, max_instances=None,
                                      tracker_config=None, filter_config=None)


def run_chunk(predictor, video, start, stop):
    return predictor.predict(str(video), frames=list(range(start, stop)), make_labels=False,
                             clean_empty_frames=False, peak_threshold=PEAK_THRESHOLD,
                             max_instances=None, return_confmaps=False, return_crops=False)


def stage_predict(sex, vk, n_frames=None, budget=HOP_BUDGET_S):
    import sleap_io as sio
    import torch
    assert torch.cuda.is_available(), 'GPU required'
    run = p_pred(sex, vk)
    chunks = run / 'chunks'
    chunks.mkdir(parents=True, exist_ok=True)
    if (run / 'PREDICT_COMPLETE.json').exists():
        log('already complete', run)
        return 0
    video = ROOT / VIDEOS[vk]
    n = n_frames or len(sio.load_video(str(video)))
    t0 = time.time()
    n_nodes = len(skeleton_nodes(sex))
    predictor = load_predictor(sex)
    done_now = 0
    for s in range(0, n, CHUNK):
        f = chunks / f'{s:06d}.npz'
        if f.exists():
            continue
        if done_now > 0 and time.time() - t0 > budget:
            log('HOP_BUDGET_REACHED; chunks this hop', done_now)
            return 75
        e = min(s + CHUNK, n)
        arr = outputs_to_arrays(list(run_chunk(predictor, video, s, e)), n_nodes)
        assert set(arr['frames_done'].tolist()) <= set(range(s, e)), (s, e, arr['frames_done'][:5])
        assert set(arr['frame'].tolist()) <= set(range(s, e))
        # predict() returned without error for the whole requested range; frames
        # with no detections are recorded as processed (no observations).
        arr['frames_done'] = np.arange(s, e, dtype=np.int64)
        tmp = chunks / f'{s:06d}.tmp.npz'
        np.savez(tmp, **arr)
        tmp.replace(f)
        done_now += 1
        log('CHUNK', sex, vk, s, e, 'instances', len(arr['frame']))
    atomic_json(run / 'PREDICT_COMPLETE.json', {'frames': n, 'chunk_frames': CHUNK,
                                                'peak_threshold': PEAK_THRESHOLD,
                                                'models': [str(d) for d in model_dirs(sex)]})
    log('PREDICT_COMPLETE', sex, vk, n)
    return 0


# ----------------------------------------------------------------- finalize

def stage_finalize(sex, vk, n_frames=None):
    import pandas as pd
    import sleap_io as sio
    import yaml
    from body_first_tracklets import Frame, Tracker
    run = p_pred(sex, vk)
    done = json.loads((run / 'PREDICT_COMPLETE.json').read_text())
    n = n_frames or done['frames']
    parts = [np.load(run / 'chunks' / f'{s:06d}.npz') for s in range(0, n, CHUNK)]
    frames_done = np.concatenate([p['frames_done'] for p in parts])
    assert np.array_equal(frames_done, np.arange(n)), 'incomplete frame coverage'
    frame = np.concatenate([p['frame'] for p in parts])
    kp = np.concatenate([p['kp'] for p in parts])
    pv = np.concatenate([p['pv'] for p in parts])
    cen = np.concatenate([p['cen'] for p in parts])
    cv = np.concatenate([p['cv'] for p in parts])
    score = np.concatenate([p['score'] for p in parts])
    assert np.all(np.diff(frame) >= 0)
    skel_src = sio.load_slp(str(p_data(sex) / 'val.slp'), open_videos=False).skeletons[0]
    nodes = list(skel_src.node_names)
    assert kp.shape[1] == len(nodes)
    cfg = yaml.safe_load((ROOT / TRACKER_CFG).read_text())
    cfg['dataset_id'] = f'v008_{sex}'
    cfg['body_node'] = nodes[0]
    tracker = Tracker(vk, 7680, 4320, cfg)
    track_id = np.full(len(frame), -1, dtype=np.int64)
    bounds = np.searchsorted(frame, np.arange(n + 1))
    has_shoulder = len(nodes) > 1 and nodes[1] == 'Shoulder'
    reasons = np.full(len(frame), '', dtype=object)
    ended = []
    for f in range(n):
        a, b = bounds[f], bounds[f + 1]
        body = kp[a:b, 0].astype(float)
        bs = pv[a:b, 0].astype(float)
        if has_shoulder:
            sh, ss = kp[a:b, 1].astype(float), pv[a:b, 1].astype(float)
        else:
            sh, ss = np.full_like(body, np.nan), np.zeros(b - a)
        fr = Frame(f, body, sh, bs, ss, np.isfinite(body).all(1), np.isfinite(sh).all(1))
        res = tracker.process(fr)
        track_id[a:b] = res['ids']
        reasons[a:b] = res['validity']['reasons']
        ended.extend(res['ended'])
    ended.extend(tracker.finish())
    names = np.array([tracker.name(int(t)) if t > 0 else '' for t in track_id], dtype=object)
    # --- tables
    od = output_dir() / sex
    od.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({'video': vk, 'frame': frame, 'sex': sex,
                       'track_id': pd.array([s if s else None for s in names], dtype='string'),
                       'instance_score': score, 'centroid_x': cen[:, 0], 'centroid_y': cen[:, 1],
                       'centroid_score': cv, 'untracked_reason': reasons.astype(str)})
    for k, nd in enumerate(nodes):
        df[f'{nd}_x'] = kp[:, k, 0]
        df[f'{nd}_y'] = kp[:, k, 1]
        df[f'{nd}_score'] = pv[:, k]
    df.to_parquet(od / f'{vk}.{sex}.observations.parquet', index=False)
    pd.DataFrame(ended).to_csv(od / f'{vk}.{sex}.tracklets.csv', index=False)
    # --- SLPs (pose + centroid), sharing track names
    video = sio.Video(filename=str(ROOT / VIDEOS[vk]), open_backend=False)
    pose_skel = sio.Skeleton(nodes=list(nodes), edges=[(e.source.name, e.destination.name) for e in skel_src.edges],
                             name=f'{sex}_pose')
    cen_skel = sio.Skeleton(nodes=['centroid'], name=f'{sex}_centroid')
    tracks_p, tracks_c = {}, {}
    lfs_p, lfs_c = [], []
    for f in range(n):
        a, b = bounds[f], bounds[f + 1]
        ip, ic = [], []
        for j in range(a, b):
            tp_ = tc_ = None
            if names[j]:
                tp_ = tracks_p.setdefault(names[j], sio.Track(name=names[j]))
                tc_ = tracks_c.setdefault(names[j], sio.Track(name=names[j]))
            ip.append(sio.PredictedInstance.from_numpy(
                points_data=kp[j].astype(float), point_scores=pv[j].astype(float),
                score=float(score[j]), skeleton=pose_skel, track=tp_))
            ic.append(sio.PredictedInstance.from_numpy(
                points_data=cen[j:j + 1].astype(float), point_scores=cv[j:j + 1].astype(float),
                score=float(cv[j]), skeleton=cen_skel, track=tc_))
        lfs_p.append(sio.LabeledFrame(video=video, frame_idx=f, instances=ip))
        lfs_c.append(sio.LabeledFrame(video=video, frame_idx=f, instances=ic))
    for kind, lfs, skel, tracks in (('pose', lfs_p, pose_skel, tracks_p), ('centroid', lfs_c, cen_skel, tracks_c)):
        lab = sio.Labels(labeled_frames=lfs, videos=[video], skeletons=[skel], tracks=list(tracks.values()))
        target = od / f'{vk}.{sex}.{kind}.slp'
        tmp = od / f'{vk}.{sex}.{kind}.tmp.slp'
        lab.save(str(tmp), embed=False)
        tmp.replace(target)
        log('WROTE', target)
    summary = {'sex': sex, 'video': vk, 'frames': n, 'detections': int(len(frame)),
               'tracked_detections': int((track_id > 0).sum()), 'tracklets': len(ended),
               'mean_detections_per_frame': float(len(frame) / n),
               'files': sorted(p.name for p in od.glob(f'{vk}.{sex}.*'))}
    atomic_json(od / f'{vk}.{sex}.FINALIZE_COMPLETE.json', summary)
    log('FINALIZE_COMPLETE', summary)
    return 0


# ----------------------------------------------------------------- smoke

def stage_smoke():
    """Every stage in miniature: 1 epoch x 2 steps per model, 80 frames of one video."""
    assert SMOKE, 'run with SMOKE=1'
    if W.exists():
        shutil.rmtree(W)
    W.mkdir(parents=True)
    stage_prepare()
    for sex in SEXES:
        for role in ('centroid', 'centered'):
            rc = subprocess.call([sys.executable, str(ROOT / 'scripts/gputest_train.py'),
                                  '--config', str(p_cfg(sex, role))])
            assert rc == 0, f'train {sex} {role} rc={rc}'
            assert (p_model(sex, role) / 'best.ckpt').is_file(), f'no best.ckpt for {sex} {role}'
            log('SMOKE_TRAIN_OK', sex, role)
    vk = 'Crab_Cam_2_2'
    for sex in SEXES:
        assert stage_predict(sex, vk, n_frames=80, budget=0) == 75     # requeue after 1 chunk
        assert stage_predict(sex, vk, n_frames=80) == 0               # resume finishes
        # cross-check make_labels=False arrays against the Labels path
        pred = load_predictor(sex)
        lab = pred.predict(str(ROOT / VIDEOS[vk]), frames=list(range(0, 2)), make_labels=True,
                           clean_empty_frames=False, peak_threshold=PEAK_THRESHOLD, max_instances=None,
                           return_confmaps=False, return_crops=False)
        nodes = skeleton_nodes(sex)
        assert list(lab.skeletons[0].node_names) == nodes, (sex, lab.skeletons[0].node_names, nodes)
        parts = [np.load(p_pred(sex, vk) / 'chunks' / f'{s:06d}.npz') for s in (0, CHUNK)]
        n_det = sum(len(p['frame']) for p in parts)
        assert n_det > 0, f'{sex}: no detections in 80 smoke frames; predict path untested'
        for p in parts:
            assert p['kp'].shape[1:] == (len(nodes), 2) and p['pv'].shape[1:] == (len(nodes),), p['kp'].shape
        arr = parts[0]

        def rows_sorted(a):
            a = a.reshape(len(a), -1)
            a = a[np.isfinite(a).any(axis=1)]          # all-NaN instances may be dropped by Labels
            a = np.nan_to_num(a, nan=-1)
            return a[np.lexsort(a.T[::-1])] if len(a) else a
        n_cmp = 0
        for lf in lab.labeled_frames:
            ref = rows_sorted(np.array([i.numpy() for i in lf.instances], dtype=float).reshape(-1, len(nodes), 2))
            got = rows_sorted(arr['kp'][arr['frame'] == lf.frame_idx].astype(float))
            assert ref.shape == got.shape and np.allclose(ref, got, atol=0.05), \
                f'labels/array mismatch {sex} f{lf.frame_idx}: {ref.shape} vs {got.shape}'
            n_cmp += len(ref)
        assert n_cmp > 0, f'{sex}: cross-check compared no instances'
        log('SMOKE_PREDICT_OK', sex, 'detections_80f', n_det, 'crosschecked_instances', n_cmp)
        stage_finalize(sex, vk, n_frames=80)
        fin = json.loads((output_dir() / sex / f'{vk}.{sex}.FINALIZE_COMPLETE.json').read_text())
        assert fin['tracked_detections'] > 0 and fin['tracklets'] > 0, fin
        log('SMOKE_FINALIZE_OK', sex, fin)
    sys.path.insert(0, str(output_dir()))
    import importlib
    ld = importlib.import_module('load_dataframe')
    for source in ('parquet', 'slp'):
        df = ld.load_dataframe(output_dir(), source=source)
        assert len(df) > 0 and {'video', 'frame', 'sex', 'track_id'} <= set(df.columns), source
        log('SMOKE_LOADER_OK', source, len(df), list(df.columns)[:8])
    atomic_json(W / 'SMOKE_COMPLETE.json', {'ok': True})
    log('SMOKE_COMPLETE')
    return 0


def main():
    assert os.environ.get('SLURM_JOB_ID'), 'Run only inside Slurm'
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['prepare', 'predict', 'finalize', 'smoke'])
    ap.add_argument('--sex', choices=SEXES)
    ap.add_argument('--video', choices=PRED_VIDEOS)
    a = ap.parse_args()
    if a.stage == 'prepare':
        return stage_prepare()
    if a.stage == 'predict':
        return stage_predict(a.sex, a.video)
    if a.stage == 'finalize':
        return stage_finalize(a.sex, a.video)
    return stage_smoke()


if __name__ == '__main__':
    sys.exit(main())
