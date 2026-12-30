#!/usr/bin/env python3
"""Answer-key files for the female temporal pilot v002 (handoff copy) (run with the SLEAP Python).

  build <pilot_dir>                  answer_key/answer_key_fNNNNNN.slp, pre-filled with model suggestions
  score <pilot_dir> <key.slp> ...    score each version of the pipeline against YOUR labels

One-node skeleton 'Body'. Only USER instances count as answers: a label with NO track = female,
a label with ANY track (Cmd+0 in SLEAP) = unsure. Males are not labeled. SLEAP allows one crab per
track per frame, so a shared 'female'/'male' track would be stripped or swapped when edited.
review_calls.csv: rows whose your_call starts with 'not' (not a crab) or 'male' are removed in version F.
"""
import json
import sys
from pathlib import Path

import numpy as np

RADIUS = 20.0


def build(pilot):
    import sleap_io as sio
    pre = json.loads((pilot / 'answer_key_prefill.json').read_text())
    summ = json.loads((pilot / 'SUMMARY.json').read_text())
    for f_str, ak in summ['answer_key'].items():
        skel = sio.Skeleton(['Body'], name='crab_body')
        clip = (pilot / ak['clip']).resolve()
        v = sio.Video.from_filename(str(clip))
        assert v.shape[0] == ak['last_frame'] - ak['first_frame'] + 1, v.shape
        inst = [sio.PredictedInstance.from_numpy(np.array([[x, y]]), skeleton=skel, score=float(s),
                                                 point_scores=np.array([s])) for x, y, s in pre[f_str]['female_low']]
        lf = sio.LabeledFrame(video=v, frame_idx=ak['labeled_frame_index_in_clip'], instances=inst)
        out = pilot / 'answer_key' / f'answer_key_f{int(f_str):06d}.slp'
        assert not out.exists(), f'{out} exists; refusing to overwrite labels'
        L = sio.Labels(labeled_frames=[lf], videos=[v], skeletons=[skel])
        L.replace_filenames(new_filenames=[clip.name])     # clip sits next to the .slp; keeps the folder portable
        sio.save_slp(L, str(out))
        sio.load_slp(str(out), open_videos=False)
        v.filename = str(clip)
        r = sio.Labels(labeled_frames=[lf], videos=[v], skeletons=[skel])
        print(out.name, '| clip frame', r[0].frame_idx, '= video frame', f_str, '| suggestions',
              len(r[0].instances), '| image', r[0].image.shape)


def match(T, Q, r=RADIUS):
    from scipy.optimize import linear_sum_assignment
    if not len(T) or not len(Q):
        return np.empty(0, int), np.empty(0, int)
    d = np.linalg.norm(T[:, None] - Q[None], axis=-1)
    pen = (max(len(T), len(Q)) + 1) * (r + 1)
    cost = np.full((len(T), len(Q) + len(T)), pen)
    cost[:, :len(Q)] = np.where(d <= r, d, 2 * pen)
    a, b = linear_sum_assignment(cost)
    k = b < len(Q)
    return a[k], b[k]


def score(pilot, keys):
    import pandas as pd
    import sleap_io as sio
    pre = json.loads((pilot / 'answer_key_prefill.json').read_text())
    T = pd.read_csv(pilot / 'tracks.csv').set_index('track')
    R = pd.read_csv(pilot / 'review_calls.csv', dtype={'your_call': str})
    call = R['your_call'].fillna('').str.strip().str.lower()
    rejected = set(R.loc[call.str.startswith(('not', 'male')), 'track'])
    kept_female = set(R.loc[call.str.startswith('female'), 'track'])
    male = set(T.index[T['male_overlap'].astype(bool)]) - kept_female
    motionless, weak = (set(T.index[T[c].astype(bool)]) for c in ('motionless', 'weak'))
    arr = lambda rows: np.array([r[:2] for r in rows], float).reshape(-1, 2)  # noqa: E731

    def minus(f, drop):
        return np.array([[x, y] for t, x, y, _ in pre[f]['pilot_points'] if int(t) not in drop], float).reshape(-1, 2)
    methods = {
        'A v008 as it was (0.2, no tracking)': lambda f: arr(pre[f]['female_baseline']),
        'B low threshold only (0.05)': lambda f: arr(pre[f]['female_low']),
        'C new tracks with gap filling': lambda f: minus(f, set()),
        'D  C minus male-overlap tracks': lambda f: minus(f, male),
        'E  D minus ALL motionless + weak': lambda f: minus(f, male | motionless | weak),
        f'F  D minus your rejects ({len(rejected)} tracks)': lambda f: minus(f, male | rejected),
    }
    tot = {m: np.zeros(3, int) for m in methods}
    for k in keys:
        lf = [x for x in sio.load_slp(str(k), open_videos=False) if len(x.user_instances)]
        assert len(lf) == 1, f'{k}: expected your labels on exactly one frame, found {len(lf)}'
        lf = lf[0]
        f = str(int(Path(lf.video.filename).stem.split('frames_')[1].split('_')[0]) + lf.frame_idx)
        assert f in pre, f'frame {f} is not an answer-key frame'
        xy = {u: np.array([i.numpy()[0] for i in lf.user_instances if (i.track is not None) == u], float).reshape(-1, 2)
              for u in (False, True)}
        Tf, Tu = xy[False], xy[True]
        assert np.isfinite(np.r_[Tf, Tu]).all(), f'{k}: a label has no position'
        print(f'frame {f}: you labeled {len(Tf)} female, {len(Tu)} unsure')
        for m, fn in methods.items():
            Q = fn(f)
            ti, pj = match(Tf, Q)
            rest = np.delete(Q, pj, axis=0)
            rest = np.delete(rest, match(Tu, rest)[1], axis=0)       # detections on 'unsure' crabs are ignored
            tot[m] += [len(ti), len(rest), len(Tf) - len(ti)]
    print(f'\n{"version":40s} found wrong missed precision recall   F1')
    for m, (tp, fp, fn) in tot.items():
        print(f'{m:40s} {tp:5d} {fp:5d} {fn:6d} {tp / max(tp + fp, 1):9.3f} {tp / max(tp + fn, 1):6.3f} {2 * tp / max(2 * tp + fp + fn, 1):5.3f}')
    return {m: v.tolist() for m, v in tot.items()}


if __name__ == '__main__':
    cmd, pilot = sys.argv[1], Path(sys.argv[2])
    build(pilot) if cmd == 'build' else score(pilot, sys.argv[3:])
