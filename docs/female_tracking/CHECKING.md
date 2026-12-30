# How to check the female tracking work

[Documentation index](../README.md) · [Plan](PLAN.md) · [Models](../V008_MODELS.md)

Paths are project-relative. Written 2026-12-23.

The plan (`PLAN.md`) makes much longer female tracks. **Whether it finds females more accurately is not yet known.**
That takes two checks by a person:
- an **answer key**: every female, labeled by hand, in a few frames;
- a **review** of the tracks the pipeline flagged as suspicious.

The pilot's files are in `checks/female_temporal_pilot_v002/`. Images, CSVs, videos and `.slp` files there are generated and **not in git**;
re-run the pilot's `track` stage to recreate them (`track.sh` in the same folder).

**Software:** you need SLEAP with its labeling window (`sleap-label`), plus Python with `sleap-io`, `numpy`, `scipy`
and `pandas`. On a Mac, read Cmd for Ctrl.

## 1. Label the females in two frames (most important)

First build the two answer-key files (once). The clips were cut by v001:

```
cd checks/female_temporal_pilot_v002
mkdir -p answer_key && cp ../female_temporal_pilot_v001/answer_key/*.mp4 answer_key/
python answer_key.py build .
```

Then open them:

```
sleap-label answer_key/answer_key_f020928.slp
sleap-label answer_key/answer_key_f021600.slp
```

- Each file opens on its frame of Crab_Cam_2_3, either **20928** or **21600**.
- The video clip sits next to each file. In the clip, these are frames 78 and 60.
- The female model's suggestions (154 and 162) are already shown. They include many mistakes on purpose.

| You see | Do this |
|---|---|
| A suggestion that is a female | Double-click it |
| A female with no suggestion | Right-click on its body and choose Add Instance, or press Ctrl+I and drag the point there |
| A crab that might be a female, but you can't tell | Add it as above, then with it selected press **Ctrl+0** ("New Track") |
| A male, or not a crab | Nothing. Leave the suggestion alone |

- **No track = female. Any track = unsure.** Unsure crabs are left out of the score.
  - Don't use tracks named "female" or "male": SLEAP allows only one crab per track in a frame. Changing one crab's
    track would strip or swap the track on the others.
- **Scan the whole frame**, not only the suggestions. Females the model missed are what we most need to count.
- You can step to nearby frames to see whether something moves, but only label the frame that opened.
- Save in place (Ctrl+S).

Frame 20928 is in the female validation set (VLM-labeled), so the model was never trained on it. Frame 21600 has no
labels anywhere.

## 2. Go through the suspicious tracks

Open `checks/female_temporal_pilot_v002/review_calls.csv` beside the pictures in `checks/female_temporal_pilot_v002/review/`. Each row names its picture, and its row in
that picture. In `your_call`, type `not` (not a crab), `male`, `female`, or leave it blank if you can't tell.

| Pictures | Tracks | What they are |
|---|---|---|
| `motionless_01`–`06` | 61 | Stayed within 4 px for at least 10 s |
| `weak_01`–`05` | 54 | Lasted at least 5 s, but the model was rarely confident |
| `male_01`–`14` | 157 | The male model sees a crab in the same place |

- Do `motionless` and `weak` first.
- For `male`, the default is already "remove", so you only need to type `female` where that's wrong.
- Each row of a picture shows one track at up to 8 times. The text on the left gives its duration, how far it moved,
  its median score, how often it overlaps a male, and its distance to the nearest burrow.

What the marks mean:

| Mark | Meaning |
|---|---|
| Red circle | Female model detection |
| Yellow circle | Position filled in by the tracker |
| Blue X | Male model's Shell point |

## 3. Score it

```
cd checks/female_temporal_pilot_v002
python answer_key.py score . answer_key/answer_key_f020928.slp answer_key/answer_key_f021600.slp
```

This compares the hand labels with each version of the pipeline. A detection counts as correct if it is within
20 px of a hand-labeled female, with each female matched at most once. Detections on "unsure" crabs are ignored.

| Version | What it is |
|---|---|
| A | Old output (threshold 0.2, single frames) |
| B | Threshold 0.05 only |
| C | New tracks, with gaps filled |
| D | C minus male-overlap tracks |
| E | D minus all motionless and weak tracks, without review |
| F | D minus only the tracks the reviewer rejected |

It prints how many were found, wrong and missed, with precision, recall and F1, for each version. Going down the
table shows which steps help, and which throw away real females.

The scorer was tested by driving SLEAP's own commands, and with VLM labels as a stand-in answer key. Those test
numbers only show that the code works. They are not results.

**Limits of this check:**
- Two frames from one 2-minute window can show a large effect, not a small one.
- The suggestions can bias the labeler toward what the model already found, which is why the full-frame scan
  matters.

## Checking new runs

`pilot.py` runs in two Slurm stages:
- `predict` (GPU): female models at 0.05 (job script `checks/female_temporal_pilot_v001/predict.sh`);
- `track` (CPU): tracking, flags, picture sheets, answer-key files (`checks/female_temporal_pilot_v002/track.sh`).

For a new window, copy the pilot folder to a new version, change `START`, `STOP`, `AK_FRAMES` and the output folder at
the top of `pilot.py`, and point the job scripts at it. It reads the full-video v008 male and female (0.2) predictions
from the v008 output folder named in `runs/v008/output_dir.txt`. The answer-key step needs the `make_clips()` call
restored in `stage_track` (v002 reused v001's clips).

Then run `answer_key.py build <folder>` and repeat steps 1–3.

## Files in the pilot folder

| File | Contents |
|---|---|
| `answer_key/` | The two files to label, and their clips (built as in step 1). Each clip is about 4 s of the original video, copied without re-encoding |
| `review/`, `review_calls.csv` | Step 2 |
| `tracks.csv` | One row per track: duration, motion, scores, flags |
| `track_points.csv.gz` | Every track position, real or filled in |
| `answer_key_prefill.json` | Detections at the two frames, for each version, used by the scorer |
| `SUMMARY.json` | All pilot settings and counts |
| `burrows_overlay_zoom.jpg` | Burrow labels drawn on a Cam 2_3 frame |
| `male_female_distance_hist.png` | Basis for the 21.5 px male distance |
| `answer_key.py` | Builds the answer-key files, and scores them |

In git: `pilot.py`, `test_tracker.py`, `answer_key.py`, the job scripts, the JSON files, `README_PILOT.md` (the original
notes for the project lead), `male_female_distance_hist.png` and `burrows_overlay_zoom.jpg`.
