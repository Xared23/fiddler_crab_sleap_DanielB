# VLM labeling progress log (male + female training sets)

Project-relative paths. Started 2026-11-25. Keep this file current: it is the
resume point after context compaction / usage limits.

## Scope of the current session (user instruction)

Pilot ONLY: 10 complete frames (5 male, 5 female), imported `--as user`, then
STOP and report. **No Slurm jobs in this session.** Human label files are never
modified (`danlabels.v007.slp`, `data/labels/Female_data/female_labels.v002.slp`).

## Frame-selection rule (all 150 frames, fixed in advance)

Both videos have 28,800 frames. 75 time slots per video, slot centre
`f_j = 192 + 384*j`, j = 0..74 (slots every 384 frames ≈ 12.8 s).

- **Male frames**: Cam 2_2 even j (38 frames) + Cam 2_3 odd j (37) = 75.
- **Female frames**: Cam 2_2 odd j (37) + Cam 2_3 even j (38) = 75.

So each sex samples each video every 768 frames (~25.6 s) across the whole
recording, the sexes interleave in time, and no (video, frame) is used twice.
No tuning on content (avoids bias toward easy/dense frames). If a frame is
unusable (camera bump, blur), use f_j + 40 and record it here.

Pilot frames (spread across both videos and early/mid/late time):

| Set | Video | Frames (j) | Prediction chunk seed |
|---|---|---|---|
| male | Crab_Cam_2_2 | 192 (0), 14016 (36), 28608 (74) | `predictions/v007_best_body_first_v001/<video>/raw/<video>.frames_SSSSSS_EEEEEE.slp` |
| male | Crab_Cam_2_3 | 7488 (19), 21312 (55) | same |
| female | Crab_Cam_2_2 | 7488 (19), 21312 (55) | `predictions/female_v002/<video>/raw/<video>.frames_SSSSSS_EEEEEE.slp` |
| female | Crab_Cam_2_3 | 192 (0), 14016 (36), 28608 (74) | same |

Chunks are 40 frames: chunk start = 40*floor(f/40), end = start+39.

## Method per frame

1. `vlm-export` the per-chunk prediction SLP with `--frames f` →
   `vlm_frames/pilot_v001/exports/`.
2. Scan the whole frame in 1280x720 tiles (6x6 grid, grid lines every 100 px),
   matching each visible crab of the target sex against the seeded predictions.
3. Close crops (64–120 px, upscale 3–4) for: missed crabs, uncertain sex,
   suspected false positives/duplicates, gross node errors.
4. Corrections: delete false positives / duplicates / wrong-sex detections;
   fix or null grossly wrong nodes; add every missed crab with visible nodes.
5. Write labels JSON `vlm_frames/pilot_v001/labels/<set>_<video>_f<frame>.json`
   and `vlm-import --as user` into a NEW per-frame file:
   - males: `data/labels/male_vlm/male_vlm_pilot.v001.<video>.f<frame>.slp`
   - females: `data/labels/female_vlm/female_v001_pilot.v001.<video>.f<frame>.slp`
   (Per-frame files make resumption safe; merge later in a Slurm prep job.)

Male node meanings (inferred from the human labels; no written definition
exists): Shell = carapace centre; Shoulder = base of the major cheliped at the
body; Elbow = proximal bend ("heel") of the major claw; Claw = tip of one claw
finger; Arm = tip of the other finger (usually within ~10 px of Claw; null when
fingers are not separable). For seeded predictions the model's Claw/Arm
assignment is kept unless clearly wrong.

Female skeleton: `docs/skeletons/female_v001.md`.

## Combining with human labels (plan, for later sessions)

- Male training set = 75 VLM frames (Cam 2_2/2_3) + the 19 human frames of
  `danlabels.v007.slp` (clip_cam2_8k.mp4), merged into a new derived SLP; human
  instances take precedence and are copied unchanged. Validation: keep the human
  held-out frames 84/1359 plus ~8 VLM frames (1 in 10, stratified by video/time).
- Female training set = 75 VLM frames + 16 human FBody frames. Centroid model
  uses all frames (anchor FBody). Centered-instance model: user decision (see
  skeleton doc §"Open ambiguities").

## Progress

| # | Set | Video | Frame | Status | Instances | Notes |
|---|---|---|---|---|---|---|
| 1 | male | Crab_Cam_2_2 | 192 | **imported** | 138 (123 kept seeds + 15 new) | seed 129: dropped 5 duplicate pairs' weaker member + 1 unverified low-score (0.22) edge detection; 1 seed given a missing Claw. ~10 ambiguous crabs (in burrows / possibly female) left unlabeled, listed in `vlm_frames/pilot_v001/labels/notes_male_Crab_Cam_2_2_f000192.md`. ~120 images. File `data/labels/male_vlm/male_vlm_pilot.v001.Crab_Cam_2_2.f000192.slp` |
| 2 | male | Crab_Cam_2_2 | 14016 | **imported** | 115 (113 kept seeds + 2 new) | seed 121: dropped 2 duplicates, 6 unverifiable (low score in water puddle / burrows, 1 high-score detection on a shell/grass at (740,3981)); nulled 1 wrong Claw. Lower-left ridges, grass and bottom rows scanned at 1x/0.4x only. ~10 crabs in the puddle left unlabeled (sex not decidable). ~75 images. File `data/labels/male_vlm/male_vlm_pilot.v001.Crab_Cam_2_2.f014016.slp` |
| 3 | male | Crab_Cam_2_2 | 28608 | todo | | |
| 4 | male | Crab_Cam_2_3 | 7488 | todo | | |
| 5 | male | Crab_Cam_2_3 | 21312 | todo | | |
| 6 | female | Crab_Cam_2_3 | 192 | todo | | |
| 7 | female | Crab_Cam_2_3 | 14016 | todo | | |
| 8 | female | Crab_Cam_2_3 | 28608 | todo | | |
| 9 | female | Crab_Cam_2_2 | 7488 | todo | | |
| 10 | female | Crab_Cam_2_2 | 21312 | todo | | |

## Session 1 stop (2026-11-25)

Stopped early, after 2 of the 10 pilot frames, to get a user decision. Female
heading nodes proved undecidable at native resolution for most females (see the
skeleton doc, "Pilot finding"), and the per-frame cost is much higher than
expected. Female frame 6 (Cam 2_3 f192) was started: its seeds were exported
(44 FBody predictions, compared with about 90 females per frame in the human
labels), but nothing was labeled or imported. Frames 3–10 were not started.

## Images viewed (running count)

- Design/orientation: ~25 images (overviews + close crops of human-labeled crabs).
- Frame 1 (male Cam 2_2 f192): ~118 images (includes method trial-and-error).
- Frame 2 (male Cam 2_2 f14016): ~53 images.
- Female feasibility (Cam 2_3 f192): 4 images.
- Total ≈ 200 images.

## Problems / observations

- No wall clock is available to the agent (no shell); elapsed time is estimated
  from tool-call counts, not measured.
- Crabs are ~25–45 px; sex at 1:1 is often ambiguous → close crops needed.
- Male prediction seeds in f192 concentrate in x≈1500–5300; the left rugged
  area, bottom and right grass edge have almost no predictions.

- Seeded male poses were checked only at ~1.2x tile scale (gross errors);
  only suspicious/low-score seeds got 3–4x crops. Node-level accuracy of kept
  seeds is the model's, not independently verified.
- Crabs whose sex could not be decided (in burrows, in the puddle) were left
  unlabeled. Under the "complete frame" rule they become implicit negatives.
- 100-px crops picked from 1.2x tiles often missed by ~30 px; 200-px crops at 2x
  work better for confirming candidates.
- Recall of missed crabs was uneven: 15 added in frame 1 vs 2 in frame 2.

## User decisions (2026-11-25, after session-1 stop)

1. Female skeleton: **option A, FBody only**.
2. Ambiguous sex: best guess, decided mainly by the enlarged claw (visible big
   claw = male; otherwise female).
3. `Arm` = **tip of the small (non-dominant) claw**. The human labels agree:
   for example, in clip frame 0 Arm lies 9–18 px from Shell, and the Shell–Arm
   edge only makes sense for this definition. The earlier assumption ("other
   finger of the big claw") was wrong; any Arm the VLM added in pilot frames
   1–2 must be re-checked.
4. Scale: usage limited (~3%/frame). Proposed instead: cheap QC/completion of
   the human frames plus ~10 new frames per sex, using Slurm-rendered review
   sheets. Awaiting approval (see chat).

## Review v001 (approved 2026-11-25): human-frame QC/completion + new frames

User approved: revise ALL human frames (19 male, 16 female) and label ~10 new
frames per sex (male: 8 new + the 2 pilot frames). Female = FBody only.

- Config / frame list: `vlm_frames/review_v001/config.json`.
- Code: `scripts/vlm_review_v001.py` (predict + render), job
  `jobs/vlm_review_v001_predict_render.sh` (GPU, job **18400392**), re-render
  `jobs/vlm_review_v001_render.sh` (CPU).
- Predictions: both models on every frame, centroid threshold 0.05, keypoints 0.2,
  `vlm_frames/review_v001/predictions/{male,female}_{clip,Crab_Cam_2_2,Crab_Cam_2_3}.slp`.
- Sheets: `vlm_frames/review_v001/sheets/`; per-frame manifests (IDs → instance
  indices) in `vlm_frames/review_v001/manifests/`.
  - Human frames: `_qc_NN` (every human instance, flagged first: red = no model
    match / node >10 px from model (orange x = model position) / other-sex model
    detection nearby) and `_cand_NN` (own-sex predictions with no human label nearby).
  - New frames: `_ov_rRcC` overview tiles with all seeds (circle colour = score:
    green ≥0.5, yellow 0.2–0.5, red <0.2; grey squares = other sex) and `_seed_NN`
    (seeds with score <0.4, near-duplicates, or other-sex detection nearby).
- Decisions: `vlm_frames/review_v001/edits/<stem>.json` (format in
  `scripts/vlm_review_v001_apply.py`), applied by `jobs/vlm_review_v001_apply.sh`
  into NEW files `data/labels/{male,female}_vlm/*vlm_revised_v001.slp` and
  `*_vlm_new_v001.slp`.
- Limitations: on human TRAINING frames the model has learned to ignore unlabeled
  crabs, so candidate recall there is weaker than on the 2 validation frames; no
  full tile scan of the human frames; node QC catches clear errors only.
- Review decisions taken during the session (2026-11-25):
  - Node QC of human labels was dropped after checking the flagged sheets for
    male f84 and female f481. Flags only mark disagreement with the model, and at
    this resolution neither side could be shown wrong, so human labels are kept
    unchanged. The completion candidates are where the value is.
  - The labelers apparently skipped crabs in burrow mouths and in water. Adds of
    these are tagged `add_burrow` / `add_water` in the edit files, so they can be
    dropped later.
  - Human female frame 1760 holds only 1 FBody label, although ~70 females are
    visible. 56 were added from candidates.
  - New male frames: the low-score seed sheet was reviewed; overview tiles were
    spot-checked on Cam2_2 f7104 (3 tiles, no missed male with a visible claw)
    and otherwise skipped.
  - New female frames: unmarked dark crabs in the 1:1 overview tiles could not
    be sexed, so overview scanning was replaced by a female-only 0.01-threshold
    run (job **18401626**, `jobs/vlm_review_v001_female_low.sh`). It produces
    `_low_NN` sheets for detections not covered by a 0.05 seed or human label,
    for all 26 female frames. Decisions go under `"low"` in the edit files.
- 0.01-threshold sheets (`_low_`) reviewed for all 10 new female frames, adding
  ~6–20 females per frame, and for human female frames 350, 481 and 1760. The
  other 13 human female frames were skipped: their yield was only 1–2 per frame.
- Apply job **18402074** (`jobs/vlm_review_v001_apply.sh`) writes the output files.
  Counts per frame go to `vlm_frames/review_v001/apply_summary.json`.
- **Result (apply job 18402074, COMPLETED 0:0):**
  - Human male, 19 frames: 99 males added (labels per frame went from 125–153
    to 129–159). Nothing deleted or moved.
  - Human female, 16 frames: 148 females added, 72 of them in frame 1760
    (1 → 73). Nothing deleted or moved.
  - New male, 8 frames: 1,141 instances (121–167 per frame) after deleting 78
    seeds. With the 2 pilot frames the file has 10 frames and 1,394 instances.
  - New female, 10 frames: 820 instances (61–94 per frame); 113 seeds deleted
    and 121 low-threshold females added.
## Review v002 (user feedback 2026-11-26)

The user spot-checked male Cam2_2 f7104, male Cam2_3 f17472, female Cam2_2 f21312
and female Cam2_3 f14016:
- **Males:** 2 false positives (water in a burrow, near the bottom of the flat
  region) and 2–3 missed males with an **extended major claw**. Missing those is
  behaviourally important.
- **Females:** 1 false positive, 1 false negative and 1 male labelled as female.
- **Decision:** keep males in burrow mouths when the body is visible.

**Plan**
- QC every VLM-originated label (manifest IDs `V<i>`), including the
  high-score seeds that v001 never reviewed.
- Male 0.01-threshold candidates (`L<j>`) plus a scan of the 16 overview tiles
  per new male frame (`vlm_frames/review_v002/sheets/*_ov_*`).
- Missed males are recorded either as Shell `marks`, posed by the
  centered-instance model, or as manual `points` (used for extended claws).
- Apply with `jobs/vlm_review_v002_apply.sh` to NEW `*_v002.slp` files and
  `added_v002_*` verification sheets.

**Jobs:** render **18404769** (COMPLETED). Note that the QC/low sheets went to
`vlm_frames/review_v001/sheets/` (shared save path) and the overview sheets to
`vlm_frames/review_v002/sheets/`.

**Progress (edits in `vlm_frames/review_v002/edits/`)**: ALL reviewed.
- **New male frames (10, incl. pilots):**
  - All VLM/seed labels were QC'd, and all 0.01-threshold candidates reviewed.
  - Overview tiles were scanned on f7104, f17472 and f20928 only; missed males
    from those scans were entered as marks/points.
  - The test apply (job 18405245, outputs in `vlm_frames/review_v002/test1/`)
    confirmed that marks→pose works via GT-centroid centered-instance inference.
- **New female frames (10):** all labels QC'd. Deleted water/burrow-hole blobs,
  dark spots and claw-like shapes (possible males).
- **Human frames:** only the VLM-added instances were QC'd (human labels untouched).
  - Recurring water-filled pit at clip (2262, 1974), confirmed at frames 200
    and 1700: removed from all 19 male frames by location (`delete_near`).
  - Recurring pale blobs in round burrow holes and a recurring water object at
    the left shore: deleted by ID.
- **Result (job 18405863, COMPLETED 0:0, 1m15s):**
  - Human male: 30 VLM adds removed; 2,592 labels in 19 frames.
  - Human female: 53 VLM adds removed; 1,554 labels in 16 frames.
  - New male, 10 frames: 79 deleted, 253 low-threshold males and 9 manual
    marks/points added; 1,538 instances (131–178 per frame).
  - New female, 10 frames: 105 deleted; 715 instances (52–85 per frame).
  - The applied review job wrote the files below.
- Final apply job **18405863** writes `*_v002.slp` next to the v001 files, plus
  `added_v002_*` verification sheets (`vlm_frames/review_v001/sheets/`).

- Pilot Arm check: the VLM-added instances in pilot frames have Arm = null (only
  model Arm points are present), so no Arm fixes were needed.

## Next steps (await user decision)

1. User chooses a female skeleton option (A/B/C) and a policy for ambiguous crabs.
2. User decides scale: full 150 frames, fewer frames, or `--as predicted`
   suggestions for human correction in the SLEAP GUI.
3. Then resume at frame 3 (male Cam 2_2 f28608, chunk 028600_028639).
