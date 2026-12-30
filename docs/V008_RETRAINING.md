# v008: retraining on human + VLM labels, full-video predictions, tracklets

[Documentation index](README.md) · [VLM labeling log](vlm_labeling_progress.md)

Project-relative paths. The user requested this chain on 2026-11-26 and wants it
to run unattended. Status lives in Slurm and in the completion markers listed
below; this file is a design and submission record, not a live status page.

## Data

The labels are the v003 files: v002 plus the hilly-side pass, which added 9
males across 6 frames.

| Sex | Files |
|---|---|
| Male | `data/labels/male_vlm/danlabels.v007.vlm_revised_v003.slp` (19 human clip frames, revised) + `male_vlm_new_v003.slp` (10 VLM frames: 8 new + 2 pilot) |
| Female | `data/labels/female_vlm/female_labels.v002.vlm_revised_v003.slp` (16 human clip frames, revised) + `female_vlm_new_v003.slp` (10 VLM frames) |

**Validation frames:**
- Male: clip 84 and 1359 (the original human held-out frames), Cam2_2 f20928, Cam2_3 f10560.
- Female: clip 481 and 1252, Cam2_2 f14400, Cam2_3 f20928.

All other frames are used for training. The derived split files are
`data/labels/v008/<sex>/{train,val}.slp`. The human originals are never modified.

## Models

Configs are `configs/v008/<sex>_<role>.yaml`. Settings are inherited unchanged
from `configs/v007_19f` (male) and `configs/female_v002` (female), with these
changes:
- the new train/val files;
- 75 epochs, with early stopping off;
- fresh weights;
- outputs in `models/v008/<sex>/<role>/`.

Each run directory keeps `best.ckpt`, `last.ckpt` and `interrupt.ckpt`, so
training can be continued later.

Females keep the same two-stage (centroid + centered-instance) structure as
`female_v002`. This is the tested path; with one node, the second stage only
refines FBody.

## Chain (jobs/v008/)

1. **`prepare.sh` (CPU):** builds the datasets and configs, and creates the
   timestamped output folder `outputs_v008_<YYMMDD_HHMM>/` directly under the
   project. Its path is recorded in `runs/v008/output_dir.txt`.
2. **`train_<sex>_<role>.sh` ×4 (gputest, 58-min hops):** the existing
   `scripts/gputest_train.py` worker. Only exit 75 requeues the same job ID; any
   other non-zero exit is fatal. Cap: 400 hops.
3. **`predict_<sex>_<video>.sh` ×4 (gputest):** waits for (`afterok`) both
   models of that sex. Runs native resolution, peak threshold 0.2, no instance
   cap, 40-frame chunks saved as `predictions/v008/<sex>/<video>/chunks/*.npz`.
   Each hop does about 40 minutes of work, then requeues. Cap: 300 hops.
4. **`finalize_<sex>_<video>.sh` ×4 (CPU, 160 GB, 10 h):** applies the
   conservative `body_first_v001` tracker. The body point is Shell for males
   and FBody for females. The tracker never bridges gaps and starts a new
   tracklet on any ambiguity. Outputs per sex/video in the output folder:
   - `.pose.slp`
   - `.centroid.slp`
   - `.observations.parquet`
   - `.tracklets.csv`
   - `FINALIZE_COMPLETE.json`

`scripts/v008_pipeline.py` holds all stages. The `smoke` stage, run as
`jobs/v008/smoke.sh`, executes every stage in miniature under
`checks/v008_smoke/` before the real chain is submitted.

## Submission

Full receipt: `runs/v008/SUBMISSION.json`. Every stage is linked by `afterok`
dependencies.

**Attempt 1 (2026-11-26):** the smoke gate 18409572 failed at the male finalize
check. `outputs_to_arrays` took the node count from sleap-nn's output array.
For a batch with no detections, sleap-nn returns a placeholder whose node axis
is not the skeleton size, and the 2-step smoke models detected nothing. The 13
dependent jobs were cancelled; no real training had started.

**Fix:**
- The node count now comes from the skeleton.
- The smoke test predicts with the existing trained models (v007_19f male,
  female_v002), so it actually exercises predict, tracking and output writing.
- The smoke test requires detections, a full-pose array-vs-Labels cross-check
  and tracked detections.

**Attempt 2 (2026-11-27), current:**

| Stage | Job IDs |
|---|---|
| Smoke gate | 18496540 |
| Prepare | 18496541 |
| Train (male centroid / male centered / female centroid / female centered) | 18496542 / 18496543 / 18496544 / 18496546 |
| Predict (male Cam2_2 / male Cam2_3 / female Cam2_2 / female Cam2_3) | 18496552 / 18496553 / 18496554 / 18496555 |
| Finalize (same order) | 18496557 / 18496558 / 18496559 / 18496560 |

The smoke run's prepare step produced these datasets, matching the real ones:

| Sex | Train | Val |
|---|---|---|
| Male | 25 frames, 3,611 instances | 4 frames, 578 instances |
| Female | 22 frames, 1,841 instances | 4 frames, 338 instances |
