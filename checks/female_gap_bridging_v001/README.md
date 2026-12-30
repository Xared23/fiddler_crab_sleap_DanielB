# Gap bridging on female tracklets (v001)

Can the male gap-bridging tool (`scripts/bridge_gaps.py`, learned S1 scorer)
link female tracks? This check runs it, unchanged, on female pilot output and
scores it with its own planted hold-out, as the male v007 study did.

**Short answer:** yes.
- **Recall on 15–30-frame hidden gaps:** the male-trained S1 at p ≥ 0.5 (the
  v007 default) has the highest recall, 0.99 on both cameras.
- **Wrong joins:** at most 1 in each camera's 199–213 test-fold plants of
  that length.
- **Retraining:** a scorer retrained on females (S1f) is no better.
- **Agreement with the pilot:** on the real window, S1 reproduces 99% of the
  pilot's short fills.

The caveats below matter, most of all that the hold-out has no decoys on
females.

Job: `jobs/female_gap_bridging_v001.slurm` (stages prep, sweep, train,
sweep_rt, finalize). Slurm 20814495, 20814496, 20820721, 20820722; finalize
was run on the login node after a folder-creation fix. Large outputs are in the
git-ignored `logs/female_gap_bridging_v001/`.

## Input

`scripts/female_gap_obs.py` writes female pilot output in the observation
schema gap bridging reads (`prediction_finalize.OBS_SCHEMA`).
- **Window:** frames 20400–22400 of each whole-video pilot run
  (`checks/female_temporal_v008_cam2_{2,3}_full`). That is 2,000 frames, the
  size of the male W2000 demo.
- **Tracklets:** each unbroken run of real detections in a pilot track is a
  tracklet. A run ends wherever the pilot filled a gap or joined at a burrow,
  so gap bridging has to make every link itself.
- **Rejected rows:** raw v008 female detections (threshold 0.05) that are in
  no pilot track are `low_body_score` rows. Gap bridging may recover them.
- **Nodes:** FBody fills `body_*` and `shell_*`. Shoulder, Elbow, Claw and Arm
  are missing, so heading, size and claw-side cues are unknown.

| | Cam 2_2 | Cam 2_3 | Male W2000 demo |
|---|---:|---:|---:|
| Rows | 274,086 | 316,740 | 243,588 |
| Tracklets | 8,395 | 7,845 | 6,718 |
| Pilot tracks | 1,259 | 1,331 | – |
| Fitted gate k (`bridge_gaps.py fit`, px) | 3.88 | 7.46 | 3.73 |

## Variants

| Variant | Link cost | Gate | Config |
|---|---|---|---|
| `hand_male` | hand (v003) | male, k = 3.73 | `configs/tracking/gap_bridging_v001.yaml` |
| `hand_female` | hand (v003) | female fit for the camera | `configs/<cam>/hand_female.yaml` |
| `s1_male` | S1 trained on males (v007 default), p ≥ 0.5 | male | `configs/tracking/gap_bridging_v007.yaml` |
| `s1f` | S1 retrained on this camera's `hand_female` hold-out, p ≥ 0.5 | female fit | `configs/<cam>/s1f.yaml` |

- **S1 under a female gate cannot run:** the scorer refuses a gate it was not
  trained with, because its distance features are divided by the gate radius.
  That refusal is correct behaviour.
- **What S1f learns from:** it uses the 15 features that carry information on
  females. The 7 heading, size and claw-side features are missing in every
  pair, which makes `--features all` fail (DEFECTS.md D-019). Four more are
  constant.
- **S1f's recorded threshold is unused.** It was trained with the `pair_oof`
  rule; that threshold is only recorded, and S1f runs at p ≥ 0.5 like the
  male default. The `pipeline` rule found no qualifying threshold on Cam 2_3
  (as for males, D-016). On Cam 2_2 it chose 0.992 for the same model.
- **Hold-out settings:** as for male W2000. Profile `short`; 34 plants, 17
  decoys and 8 flicker singletons per gap length; gaps
  1, 2, 3, 5, 10, 15, 20, 30, 45 and 60; seeds 0–4; horizons 5–60.
- **Test fold:** the test fold is 40% of tracklets, split by tracklet id. S1f
  never saw it.

## Hold-out at horizon 30 (`holdout_h30.csv`)

Recall pools the planted gaps of each length group. A "wrong" join is a plant
linked to the wrong tracklet. For gaps of 45–60 frames, any join is wrong,
because they are longer than the horizon.

**Test fold** (fair to S1f):

| Camera | Variant | Recall, 1–10 | Recall, 15–30 | Wrong joins, 1–30 | Wrong joins, 45–60 |
|---|---|---:|---:|---:|---:|
| Cam 2_2 | hand_male | 0.993 | 0.905 | 0 | 0 |
| | hand_female | 1.000 | 0.905 | 0 | 0 |
| | **s1_male** | 1.000 | **0.990** | 1 | 1 |
| | s1f | 1.000 | 0.975 | 1 | 1 |
| Cam 2_3 | hand_male | 0.994 | 0.887 | 0 | 0 |
| | hand_female | 0.997 | 0.962 | 0 | 0 |
| | **s1_male** | 0.997 | **0.991** | 0 | 0 |
| | s1f | 0.997 | 0.986 | 2 | 1 |

- **Plant counts:** Cam 2_2 has 301 plants at gaps 1–10, 199 at 15–30 and
  133 at 45–60. Cam 2_3 has 332, 213 and 118.
- **All plants:** pooled over both folds (850 / 510 / 340 per camera), the
  order is the same. For example, at gaps 15–30 the recall is 0.994 vs 0.914
  for `s1_male` vs `hand_male` on Cam 2_2, and 0.986 vs 0.880 on Cam 2_3.

What the hold-out shows:
- **Up to 10 frames,** every variant recovers ≥ 99% of plants with no wrong
  joins.
- **At 15–30 frames, the cost model matters more than the gate.**
  - The hand cost loses 4–12% of plants.
  - A female gate helps the hand cost on Cam 2_3, where females move twice
    as far as males (0.887 → 0.962). It changes nothing on Cam 2_2, whose
    fitted gate (3.88) is close to the male one (3.73).
  - S1 gets 0.99 under the male gate on both cameras.
- **Retraining on females does not help.**
  - S1f's recall is level with or below the male-trained S1.
  - Its wrong joins over all plants are 7 vs 2 on Cam 2_3, and 4 vs 6 on
    Cam 2_2.
  - It has only position, motion and length to learn from, and the male
    model already uses those.
- **What S1 costs:** a few wrong joins on gaps longer than the horizon (at
  most 5 of 340 plants of 45–60 frames). The hand cost makes none.

## Agreement with the pilot on the real window (`agreement.csv`)

Gap bridging runs on the unplanted window (seed 0, horizon 30). The pilot's
links are not ground truth; this shows where the two linkers differ.
- A **fill** is a pilot link of ≤ 10 missing frames.
- A **burrow join** is a pilot link of up to 300 frames at a burrow.
- A **new join** is gap bridging joining runs of two different pilot tracks.

| Camera | Variant | Trajectories | Fills reproduced | Fills contradicted | Burrow joins reproduced | New joins | New joins with a near-male track |
|---|---|---:|---:|---:|---:|---:|---:|
| Cam 2_2 | hand_male | 1,302 | 6,740 / 6,818 | 22 | 182 / 318 | 159 | 7 |
| | s1_male | 1,239 | 6,760 / 6,818 | 16 | 197 / 318 | 191 | 13 |
| | s1f | 1,236 | 6,768 / 6,818 | 11 | 197 / 318 | 190 | 13 |
| Cam 2_3 | hand_male | 1,426 | 6,054 / 6,135 | 23 | 200 / 379 | 152 | 9 |
| | hand_female | 1,333 | 6,118 / 6,135 | 12 | 211 / 379 | 179 | 10 |
| | s1_male | 1,349 | 6,078 / 6,135 | 22 | 213 / 379 | 197 | 12 |
| | s1f | 1,390 | 6,050 / 6,135 | 3 | 211 / 379 | 194 | 13 |

(`hand_female` on Cam 2_2 is within 3 links of `hand_male`; see
`agreement.csv`.)
- **Pilot fills:** all variants reproduce ≥ 98.6% of them. The rest are
  mostly left open (no link), not contradicted.
- **Burrow joins:** 53–62% are reproduced.
  - Almost all of the rest lie beyond the 30-frame horizon: S1 misses only
    1–2 burrow joins of ≤ 30 frames per camera, the hand cost 15–16.
  - Gap bridging does not reach past 30 frames, so burrow joins stay the
    separate link class GAP_BRIDGING_VS_PILOT.md recommends.
- **New joins:** gap bridging adds 150–200 joins between different pilot
  tracks, mostly across 16–30 frames.
  - This is the same ground that `scripts/female_gap_link.py` covers
    (checks/female_gap_link_v001), there between pilot tracks rather than
    runs.
  - Up to 13 per camera join a near-male (`male_overlap`) track to another
    kind of track. Those are the likeliest identity switches.

## Limits

- **No decoys on females.** Gap bridging's decoys need a donor whose claw
  side or size differs from the target (`holdout._choose_decoy`,
  `cues_differ`). Females have neither cue, so 0 of 17 decoys per gap were
  placed (`decoy_planted` = 0).
  - Precision here counts only plants joined to the wrong tracklet. A track
    whose true continuation is missing is not tested.
  - `checks/female_gap_link_v001` does test that case (decoys delete the
    continuation): precision ≥ 0.997 on 11–30-frame gaps.
- **Easy plants.** Plants come from long tracklets of 10 frames or more, cut
  to the demo's natural mix of short and long halves (`--profile short`).
  The pilot's flags are not used to choose them, so motionless and
  near-male tracks are planted too.
- **One window of 2,000 frames per camera.** For males, hand-cost precision
  fell as the window grew (v007 scaling, D-016).
- **Pilot-derived tracklets.** Detection errors the pilot made, and its
  choice of which detections to accept, carry into the input.

## Files

| File | Contents |
|---|---|
| `holdout_h30.csv` | hold-out table above, both folds |
| `agreement.csv`, `agreement/<cam>.json` | agreement with the pilot's links (`scripts/female_gap_bridge_eval.py`) |
| `compare/<cam>/{test,all}/` | `bridge_gaps.py compare` output (by gap, by horizon, promotion rule) |
| `configs/<cam>/` | gate fit, `hand_female.yaml`, `s1f.yaml` (loads the model below) |
| `models/<cam>/` | S1f model, manifest, per-gap metrics, training log |
| `input/<cam>/INPUT.json` | input counts |
| `tables.py` | the script that wrote the two CSV tables (reads `logs/female_gap_bridging_v001`) |
