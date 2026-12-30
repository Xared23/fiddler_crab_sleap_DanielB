# v008 models: what they are, how good they are, how to run them

[Documentation index](README.md) · [Female tracking plan](female_tracking/PLAN.md) · [How to check it](female_tracking/CHECKING.md) ·
[v008 training record](V008_RETRAINING.md) · [VLM labeling log](vlm_labeling_progress.md)

Paths are project-relative. Written 2026-12-30.

## The latest models

| Sex | Model folders | Training |
|---|---|---|
| Male | `models/v008/male_r200/{centroid,centered}` | v008 labels, resumed from 75 to 200 epochs |
| Female | `models/v008/female/{centroid,centered}` | v008 labels, 75 epochs |

Ignore `models/v008/male/`. It holds the 75-epoch male models, which the 200-epoch run replaced.

**The checkpoints (`best.ckpt`) are not in git** (`*.ckpt` is ignored). The four come to 140 MB, and two are 53 MB
each. They are on Della in the folders above, and in the Dec 23 handoff folder. Each folder in git has
`training_config.yaml`, `initial_config.yaml` and `training_log.csv`. `best.ckpt` plus `training_config.yaml` is all
sleap-nn needs to load a model.

Both are SLEAP **top-down** models:
- the **centroid** model finds each crab;
- the **centered-instance** model then places the body points in a 192 px crop around it.

| | Points ("nodes") | Anchor | Training set | Validation set |
|---|---|---|---|---|
| Male | Shell, Shoulder, Elbow, Claw, Arm (Arm = tip of the small claw) | Shell | 25 frames, 3,611 crabs | 4 frames, 578 crabs |
| Female | FBody (one point) | FBody | 22 frames, 1,841 crabs | 4 frames, 338 crabs |

Both run on full-resolution frames (7680×4320, scale 1.0), converted to grayscale. Training and validation splits are in
`data/labels/v008/<sex>/{train,val}.slp`. How they were built is in [V008_RETRAINING.md](V008_RETRAINING.md).

## Who labeled the training sets

Both sets are about two-thirds human labels. The human frames all come from one clip (`clip_cam2_8k.mp4`); the
VLM-only frames come from the full videos, and the VLM started those from model predictions.

### Male

The 25 training frames hold 3,571 labels (crabs with a visible Shell point), and 2,262 of them (63%) were placed by
a person. Counts were checked against the original human file `danlabels.v007.slp` (19 frames, project root), and
every original human point is still in place.

| Frames | Count | Labels | Origin |
|---|---|---|---|
| Human-labeled clip frames | 17 | 2,322 | 2,262 by a person, 60 added by the VLM (1–7 per frame) |
| VLM-only frames (4 from Crab_Cam_2_2, 4 from Crab_Cam_2_3) | 8 | 1,249 | VLM, starting from model predictions |

- **Two of the VLM frames came from the first VLM pilot:** Cam 2_2 frames 192 and 14016.
- **Validation:** 2 human frames (clip frames 84 and 1359) and 2 VLM-only frames (Cam 2_2 frame 20928, Cam 2_3
  frame 10560).
- **Why 3,571 and not 3,611:** the v008 record counts 3,611 crabs, but 40 of them have no Shell point placed.

### Female

The 22 training frames hold 1,841 labels, and 1,185 of them (64%) were placed by a person. Counts were checked
against the original human file `data/labels/Female_data/female_labels.v002.slp`, and every original human point is
still in place.

| Frames | Count | Labels | Origin |
|---|---|---|---|
| Human-labeled clip frames (from `clip_cam2_8k.mp4`) | 14 | 1,274 | 1,185 by a person, 89 added by the VLM |
| VLM-only frames (from Crab_Cam_2_2 and 2_3) | 8 | 567 | VLM, starting from model predictions |

- **Frame 1760 is essentially VLM-labeled:** it had 1 human label, and the VLM added 59. Counting it that way, the
  set is 13 human frames and 9 mostly VLM frames.
- **The rest barely changed:** the other 13 human frames gained 0–4 VLM labels each.
- **Validation:** 2 human frames (clip frames 481 and 1252) and 2 VLM-only frames (Cam 2_2 frame 14400, Cam 2_3
  frame 20928).

## Accuracy

Scored on the 2 held-out frames that were labeled entirely by a person, for each sex. A prediction counts as correct
if its body point is within 20 px of a true crab, with each crab matched at most once. Source:
`checks/v008_validation/`.

| Model | Precision | Recall | F1 | Median error |
|---|---|---|---|---|
| Male v008, 200 epochs (**current**) | 0.902 | 0.924 | 0.913 | 1.9 px |
| Male v008, 75 epochs | 0.860 | 0.903 | 0.881 | 2.3 px |
| Male v007 (previous) | 0.915 | 0.924 | 0.919 | 1.7 px |
| Female v008 (**current**) | 0.738 | 0.766 | 0.752 | 2.6 px |
| Female v002 (previous) | 0.824 | 0.636 | 0.718 | 2.5 px |

**How to read these numbers:**
- They come from 2 frames per sex, and those same frames helped choose the saved checkpoint.
- **The male model** is about as good as v007, not better.
- **The female model is the weak point.** In a hand check of 50 female detections that matched no label, about a
  third were real females, a few were males, and the rest were not crabs.
- **Scoring on VLM frames is partly circular:** the VLM labels started from earlier model predictions, so they partly
  check a model against its own guesses.

This is why the female plan ([PLAN.md](female_tracking/PLAN.md)) uses information across frames.

## Running them

`checks/handoff_check_v001/predict_example.py` runs either model on chosen frames and writes a `.slp`:

```
python checks/handoff_check_v001/predict_example.py --models <folder with male/ and female/> --sex female \
    --video crab_vids/Crab_Cam_2_3.mp4 --frames 20928 21600 --out female.slp
```

- **Folder layout:** `--models` expects `male/` and `female/` subfolders, each holding `centroid/` and `centered/` (as
  in `checks/handoff_check_v001/models/`, which is not in git).
- **Tested** on 2026-12-23 (Slurm job 20515786) with Python 3.13.13, sleap-nn 0.3.3, sleap-io 0.9.2,
  torch 2.13.0+cu130 and lightning 2.6.5.
- **Speed:** about 5 s for 2 frames on an 80 GB GPU, after loading.
- **Peak threshold** (minimum confidence for keeping a detection): the full-video runs used 0.2. The female tracking
  plan uses 0.05 and lets tracking decide.
- **Full videos:** `scripts/v008_pipeline.py` runs them in resumable chunks under Slurm (`jobs/v008/`).

## Burrows

`data/labels/burrows/BurrowLabels3.slp` holds 282 `Burrow` points per frame. They were labeled on frames 563 and 948 of
`clip_cam2_8k.mp4`, in full-frame pixels.
- **Crab_Cam_2_3:** they fit with **no shift**, checked by eye. An automatic fit's (−7, −9) px shift was wrong (see
  `checks/female_temporal_pilot_v002/burrows_overlay_zoom.jpg`).
- **Other videos:** overlay the points on a frame first.
- **More detail:** [BURROW_LOCATIONS.md](BURROW_LOCATIONS.md).
