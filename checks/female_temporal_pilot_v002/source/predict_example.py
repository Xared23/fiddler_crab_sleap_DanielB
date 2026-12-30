#!/usr/bin/env python3
"""Run the handed-off crab models on some frames of a video (sleap-nn).

  python predict_example.py --models ../models --sex male   --video Crab_Cam_2_3.mp4 --frames 20928 20929 --out male.slp
  python predict_example.py --models ../models --sex female --video Crab_Cam_2_3.mp4 --start 20400 --stop 20440 --out f.slp

Each model folder needs only best.ckpt + training_config.yaml. The data paths inside training_config.yaml
point at the original cluster; inference does not use them.
Threshold: 0.2 is what our full-video runs used. The female temporal pilot used 0.05, then tracked (see PLAN.md).
"""
import argparse
import sys
import time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', required=True, help='folder holding male/ and female/')
    ap.add_argument('--sex', choices=['male', 'female'], required=True)
    ap.add_argument('--video', required=True)
    ap.add_argument('--frames', type=int, nargs='*')
    ap.add_argument('--start', type=int)
    ap.add_argument('--stop', type=int, help='exclusive')
    ap.add_argument('--threshold', type=float, default=0.2)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--out', required=True, help='.slp to write')
    a = ap.parse_args()
    frames = a.frames or list(range(a.start, a.stop))
    from sleap_nn.inference.predictor import Predictor
    import sleap_io as sio
    m = Path(a.models) / a.sex
    dirs = [str(m / 'centroid'), str(m / 'centered')]       # top-down: centroid first, then centered-instance
    t = time.time()
    pred = Predictor.from_model_paths(dirs, device=a.device, batch_size=1, peak_threshold=a.threshold,
                                      max_instances=None, tracker_config=None, filter_config=None)
    labels = pred.predict(a.video, frames=frames, make_labels=True, peak_threshold=a.threshold, max_instances=None)
    assert not Path(a.out).exists(), f'{a.out} exists'
    sio.save_slp(labels, a.out)
    counts = {lf.frame_idx: len(lf.instances) for lf in labels}
    print(f'{a.sex}: {len(frames)} frames, {sum(counts.values())} crabs, per frame {counts} '
          f'nodes {labels.skeletons[0].node_names} ({time.time() - t:.0f} s) -> {a.out}')


if __name__ == '__main__':
    sys.exit(main())
