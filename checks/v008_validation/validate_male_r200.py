#!/usr/bin/env python3
"""Male validation after resuming v008 male training to 200 epochs.

Same frames, matching and settings as validate_v008.py (imported), for three
model sets: previous (v007_19f), v008 (75 epochs), v008_r200 (resumed to 200).
Writes only into checks/v008_validation/male_r200/.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import validate_v008 as V  # noqa: E402

vp = V.vp
V.OUT = HERE / 'male_r200'
V.MODELS = {
    'previous': {'male': [str(vp.ROOT / p) for p in vp.REF_MODELS['male']]},
    'v008': {'male': [str(vp.p_model('male', 'centroid')), str(vp.p_model('male', 'centered'))]},
    'v008_r200': {'male': [str(vp.ROOT / 'models/v008/male_r200/centroid'),
                           str(vp.ROOT / 'models/v008/male_r200/centered')]},
}


def main():
    V.OUT.mkdir(exist_ok=True)
    final = V.OUT / 'VALIDATION_male_r200.json'
    assert not final.exists(), 'already published; refusing to overwrite'
    for d in V.MODELS['v008_r200']['male']:
        assert (Path(d) / 'TRAINING_COMPLETE').is_file(), f'training not complete: {d}'
    sex = 'male'
    val_keys = sorted(vp.VAL[sex])
    truth_v8, nodes = V.truth_from(f'data/labels/v008/{sex}/val.slp', lambda k: k in vp.VAL[sex])
    hpath, hframes = V.HUMAN[sex]
    truth_h, _ = V.truth_from(hpath, lambda k: k[0] == 'clip' and k[1] in hframes)
    frames_by_video = {}
    for vk, f in val_keys:
        frames_by_video.setdefault(vk, []).append(f)
    res = {'settings': {'radii_px': V.RADII, 'primary_radius_px': V.PRIMARY,
                        'peak_threshold': vp.PEAK_THRESHOLD, 'models': V.MODELS}, 'results': {}}
    for mk in V.MODELS:
        preds = V.predict(sex, mk, frames_by_video)
        groups = {'v008_val/all4': (truth_v8, val_keys),
                  'v008_val/clip2': (truth_v8, [k for k in val_keys if k[0] == 'clip']),
                  'v008_val/vlm2': (truth_v8, [k for k in val_keys if k[0] != 'clip']),
                  'human_original/clip2': (truth_h, sorted(truth_h))}
        for k in val_keys:
            groups[f'v008_val/{k[0]}_{k[1]}'] = (truth_v8, [k])
        for g, (T, keys) in groups.items():
            res['results'][f'{sex}/{mk}/{g}'] = V.score(T, preds, keys, nodes, True)
            r = res['results'][f'{sex}/{mk}/{g}']['by_radius'][V.PRIMARY]
            V.log(sex, mk, g, 'P=%.3f R=%.3f F1=%.3f' % (r['precision'] or 0, r['recall'] or 0, r['f1'] or 0))
    tmp = final.with_suffix('.tmp')
    tmp.write_text(json.dumps(res, indent=1, default=float))
    tmp.replace(final)
    V.log('wrote', final)


if __name__ == '__main__':
    main()
