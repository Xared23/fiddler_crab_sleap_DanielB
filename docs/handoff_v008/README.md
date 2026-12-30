# Fiddler crab handoff (2026-12-23)

This folder has three things:
1. the newest male and female detection models;
2. the plan for turning flickering female detections into reliable tracks;
3. how to check whether that plan works.

| Read | For |
|---|---|
| this file | the models, and how to run them |
| [`PLAN.md`](PLAN.md) | the post-prediction plan, step by step, with what a 2-minute pilot found |
| [`CHECKING.md`](CHECKING.md) | how to check the results by hand, and a ready-to-label kit from the pilot |

## Contents

```
models/
  male/{centroid,centered}/     best.ckpt + training_config.yaml   (v008, trained to 200 epochs)
  female/{centroid,centered}/   best.ckpt + training_config.yaml   (v008, 75 epochs)
burrows/BurrowLabels3.slp       282 hand-labeled burrow positions (full-frame pixels)
code/
  predict_example.py            run either model on frames of a video -> .slp
  pilot.py                      the pilot's tracker and flagging (reference implementation)
  test_tracker.py               synthetic tests for the tracker in pilot.py
check_kit/                      everything CHECKING.md uses (about 130 MB, mostly 2 short video clips)
SHA256SUMS                      checksums for every file
```

## The models

Both are SLEAP **top-down** models, which work in two stages:
- the **centroid** model finds each crab;
- the **centered-instance** model then places the body points in a crop around each crab.

Run the centroid model first, then the centered model.

| | Points ("nodes") | Anchor point | Training data |
|---|---|---|---|
| Male | Shell, Shoulder, Elbow, Claw, Arm (Arm = tip of the small claw) | Shell | 25 frames, 3,611 crabs |
| Female | FBody (one point) | FBody | 22 frames, 1,841 crabs |

**Model details:**
- Both run on full-resolution frames (7680×4320, scale 1.0), converted to grayscale internally.
- The centered model uses 192 px crops.
- Training labels are human labels, revised and added to with a vision-language model (VLM).
- Each validation set has 4 frames:
  - male: clip frames 84 and 1359, Cam 2_2 frame 20928, Cam 2_3 frame 10560;
  - female: clip frames 481 and 1252, Cam 2_2 frame 14400, Cam 2_3 frame 20928.

**Accuracy** on the two held-out frames that were labeled entirely by a person, for each sex. A prediction counts as
correct if its body point is within 20 px of a true crab, with each crab matched at most once.

| Model | Precision | Recall | F1 | Median error |
|---|---|---|---|---|
| Male v008, 200 epochs (**this one**) | 0.902 | 0.924 | 0.913 | 1.9 px |
| Male v007 (previous) | 0.915 | 0.924 | 0.919 | 1.7 px |
| Female v008 (**this one**) | 0.738 | 0.766 | 0.752 | 2.6 px |
| Female v002 (previous) | 0.824 | 0.636 | 0.718 | 2.5 px |

**How to read these numbers:**
- Only 2 frames per sex, and the same frames helped choose the saved checkpoint.
- **The male model** is about as good as the previous one, not better.
- **The female model is the weak point.**
  - Females are small and often hard to tell apart from mud, shells and burrow rims, even by eye.
  - In a hand check of 50 female detections that matched no label, about a third were real females, a few were
    males, and the rest were not crabs.
  - Most female training labels were made by a VLM starting from earlier model predictions. So scoring a model on
    VLM-labeled frames partly checks it against its own guesses.
- This is why the plan in `PLAN.md` uses information across frames rather than single frames.

### Running them

Tested on 2026-12-23. In this setup, each model folder was cut down to only `best.ckpt` and `training_config.yaml`, and
predicted on 2 frames of Crab_Cam_2_3 on a GPU.

```
python code/predict_example.py --models models --sex female --video Crab_Cam_2_3.mp4 --frames 20928 21600 --out female.slp
python code/predict_example.py --models models --sex male   --video Crab_Cam_2_3.mp4 --start 20400 --stop 20440 --out male.slp
```

- Tested versions: Python 3.13.13, sleap-nn 0.3.3, sleap-io 0.9.2, torch 2.13.0+cu130, lightning 2.6.5.
- Speed: about 5 s for 2 frames on an 80 GB GPU, after loading.
- Data and checkpoint paths inside `training_config.yaml` point to the original cluster. Inference ignores them.
- **Peak threshold** is the minimum confidence for keeping a detection.
  - 0.2 is the default, and what our full-video runs used.
  - The female plan instead predicts at 0.05 and lets tracking decide (see `PLAN.md`).

## Burrows

`burrows/BurrowLabels3.slp` holds one `Burrow` point per burrow, 282 per frame. They were labeled on two frames
(563 and 948) of a Cam 2 clip (`clip_cam2_8k.mp4`), in full-frame pixels.
- **Crab_Cam_2_3:** they line up with the burrows with **no shift**. This was checked by eye on an overlay; a shift
  of (−7, −9) px that an automatic fit suggested was clearly wrong. See `check_kit/burrows_overlay_zoom.jpg`.
- **Any other video or camera:** the alignment has not been checked, so overlay the points on a frame first.

## Not included

These are available on request:
- training labels;
- full videos;
- full-video predictions;
- the earlier models.

The handed-off files are byte-for-byte copies of the originals (checksums in `SHA256SUMS`).
