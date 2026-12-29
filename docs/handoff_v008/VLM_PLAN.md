# A vision-model pass that stays independent of the female labels

[Documentation index](../README.md) · [Hand-off plan](PLAN.md) ·
[Pilot reproduction](PILOT_REPRODUCTION.md) · [Gap bridging vs the pilot](GAP_BRIDGING_VS_PILOT.md)

The hand-off plan asks for "a combination of human and VLM checking" of flagged
female tracks. The two full-video pilot runs flag 4,357 tracks for review
(2,027 on Cam 2_2 and 2,330 on Cam 2_3). That is too many for a person.

**The risk.** A VLM made most of the female training labels (hand-off README;
details in [TRAINING_LABELS.md](TRAINING_LABELS.md)). It was Claude, model and
prompt unknown, so a Claude-based check may be the labelling model itself.
If a VLM also checks the tracks, its systematic mistakes get confirmed instead
of caught. Examples are calling mud, shells or burrow rims crabs. So every
check of the VLM must rest on human labels that no VLM has touched.

## Steps

1. **Blind human labels first** (built: `checks/female_blind_labels_v001/`,
   `crab review blind-sample`, `src/fiddler_crab/review/blind_sample.py`; until
   2026-12-27 `scripts/female_blind_sample.py`).
   - 50 tracks per group per camera (`male_overlap`, `motionless`, `weak`, and
     `unflagged` as a control), spread over 5 time bins: 400 tracks.
   - The unflagged control measures what the flags miss.
   - Ids are shuffled. Strips show no flag, score, track or camera; the key is
     in `_key/`.
   - Labellers answer three questions per track: crab or not, sex, and whether
     it is one animal throughout. Two labellers working separately, in their
     own copies of `labels.csv`, also give human-to-human agreement. That is
     the ceiling the VLM can be held to.
   - Built by Slurm 20805571 (32 min of CPU, seed 0). The 400 strips (72 MB) are
     git-ignored and pinned in `PAYLOAD_SHA256SUMS`. Command:
     `STAGE=blind sbatch --time=05:00:00 jobs/v008_pilot_cpu.slurm --run Crab_Cam_2_2
     checks/female_temporal_v008_cam2_2_full crab_vids/Crab_Cam_2_2.mp4 --run Crab_Cam_2_3
     checks/female_temporal_v008_cam2_3_full crab_vids/Crab_Cam_2_3.mp4 --out checks/female_blind_labels_v001`.
2. **Give the VLM different evidence from the labelling VLM.**
   - The training labels came from single frames. The strips show 10 moments
     over the track plus context, so movement is visible.
   - Use a different model or prompt from the one that made the labels. Ask
     the collaborator which VLM and prompt they used.
   - Don't tell it the flag or the pilot's hypothesis. Run each call twice;
     disagreements become `unsure`.
3. **Score the VLM against the human labels, one group at a time.**
   - Hand a group to the VLM only where its agreement clears a bar set in
     advance. One example is the lower 95% bound on agreement for "not a crab"
     of at least 0.95.
   - Everything else, and every `unsure`, goes to a person.
4. **Never feed VLM calls back as labels.** Keep VLM calls in their own column
   (as `claude_call` sits beside the human `verdict` in
   `checks/female_identity_check_v001/events.csv`). Retraining (hand-off
   direction 5) uses only labels a person has checked.
5. **Keep auditing.** A person re-checks a random 5% of accepted VLM calls on
   every new video.

## What is built (2026-12-27)

The interface, the calls table, the repeat rule and the per-group scoring are
in `src/fiddler_crab/vlm/` ([Architecture](../ARCHITECTURE.md#vision-model-check)):
- `crab vlm call --sample checks/female_blind_labels_v001 --model stub --out <dir>`
  writes `vlm_calls.parquet`;
- `crab vlm score --calls ... --key .../_key/KEY.csv --labels labels_AB.csv [--labels labels_CD.csv]`
  writes per-group coverage, agreement and `not_crab` precision with exact 95%
  intervals, `hand_to_model` against the bar, and the human-to-human ceiling;
- `configs/pipeline/female_blind_vlm_stub_v001.yaml` runs both through `crab run`.

The only model is a stub that answers `unsure` to everything. Two things are
still open:
- **The labels.** The 400 human labels are not in yet.
- **The model.** A real model is chosen only once the collaborator says which
  VLM and prompt made the training labels (step 2).

The bar has a sample-size consequence. With no mistakes, the lower 95% bound
reaches 0.95 only from 72 `not_crab` calls in a group. A group has 100 labelled
tracks (50 per camera), so a group can pass only if the model calls most of
them `not_crab` and gets every one right.

## Using the labels without a VLM

The same labels answer the hand-off's own questions directly:
- the share of each flag group that is not a crab, which decides whether a
  group can be dropped without review (`CHECKING.md`, version E against F);
- the share of unflagged tracks that are not crabs;
- how often a track changes animal.

Group shares are per track. `_key/KEY.csv` keeps `n_real` per track, so the
results can be re-weighted by detections.
