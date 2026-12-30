# Project documentation and notes

All canonical project README/Markdown notes live in this `docs/` directory.
The project-root and dataset-root README entry points are short navigation
pointers, not duplicate copies of the notes. Dependency documentation and hidden
agent/tool configuration are deliberately excluded from this reorganization.

<<<<<<< HEAD
## Start here: v008 models and female tracking (December 2026)

- **[v008 models: what they are, accuracy, who labeled the training data, how to run them](V008_MODELS.md)**
  — current male (200 epochs) and female models, both training sets; checkpoints are not in git.
- **[Plan: from flickering female detections to reliable tracks](female_tracking/PLAN.md)**
  — the four-step plan (low threshold, gap filling, motionless flags, male cross-check) plus burrows, and what a
  2-minute pilot found.
- **[How to check the female tracking work](female_tracking/CHECKING.md)**
  — label an answer key, review flagged tracks, score each step. Not done yet, so accuracy gains are unmeasured.
- [v008 retraining: data, splits, job chain](V008_RETRAINING.md)
- [VLM labeling log](vlm_labeling_progress.md) and [female skeleton notes](skeletons/female_v001.md)
- Pilot code and the original notes for the project lead: `checks/female_temporal_pilot_v002/` (`README_PILOT.md`);
  validation: `checks/v008_validation/` (project-relative).
=======
## The pipeline: how it fits together and how to work on it

- **[Architecture](ARCHITECTURE.md)**: the stages (predict, tracklets, gap bridging,
  vision-model check, analysis), what each reads and writes, run files and
  `crab run`, stage receipts, and the package layout.
- **[Contributing](CONTRIBUTING.md)**: branches and pull requests into `sam`,
  hand-offs, local checks, adding a stage, and what never to do.
- **[Data policy](DATA.md)**: where outputs live, what git tracks (nothing new over 1 MB),
  and how a reported result keeps its receipts.
- [Frozen code (`legacy/`)](../legacy/README.md): code that produced committed
  results, and the package copies that replace it.
>>>>>>> origin/sam

## Active data, archive, and collaborator demo

- **[Uploaded burrow locations: counts and pixel spacing](BURROW_LOCATIONS.md)**
  — 282 annotations in each of two frames; right-bank counts and within-frame
  nearest-neighbor distances; no cross-frame physical-burrow deduplication.
- **[Female + male + fixed-burrow demo extension](demo/FEMALE_BURROWS.md)**
  — same 2,000 frames; combined GUI SLPs, female rows/experimental tracklets,
  and a copied burrow source with an explicit static-reference map.
- **[2,000-frame collaborator demo replacement](demo/REPLACEMENT_2000.md)**
- [Data inventory, v004 archive and historical 300-frame demo/Git diagnosis](demo/PREPARATION.md)
  — v004 payloads archived with unchanged hashes; v007 remains active.
  Records the earlier 300-frame preparation and Git diagnosis. The current
  replacement covers frames 13410–15409 in lossless video chunks; validation,
  local commit and push have separate receipts.
- [Demo bundle instructions](../demo/crab_cam2_2_middle_2000/README.md)
  — require the bundle's `DEMO_COMPLETE.json` before using generated payloads.
- **[2,000-frame collaborator demo](demo/REPLACEMENT_2000.md)** — original frames
  13410–15409 in lossless video chunks ([bundle instructions](../demo/crab_cam2_2_middle_2000/README.md)).
  On `sam` it is added beside the 300-frame demo, which stays the gap-bridging
  reference set (golden tests, hold-out sweeps); its frames 14250–14549 are
  row-identical to the 300-frame demo.

## Earlier training (v007 male, female_v002) and models

- **[Female FBody training, held-out validation, and both-video predictions](FEMALE_V002.md)**
  — isolated `female_v002` pipeline using the latest male training worker;
  14 train / 2 validation frames, one `FBody` node; job receipts distinguish
  submission from completed results. Burrow labels are inventoried only.
- **[Paused training: model locations and exact resume procedure](RESUME_V007_TRAINING.md)**
  — centroid paused after 104 completed epochs plus a partial 105th, step 21,212;
  75/100-epoch snapshots verified; frozen latest/best model pairs available.
- [Project overview and layout](PROJECT.md)
- [75/100-epoch checkpoint mechanism and provenance](milestone_checkpoints.md)
- [Original retraining decisions and historical review](retraining_v007.md)
  — contains clearly marked superseded sections; not a live job-status report.

## v008 hand-off (male and female models, female temporal pilot)

- **[Where the hand-off's files live, and their checksums](handoff_v008/INTEGRATION.md)**
  — v008 male (5-node) and female (1-node) top-down models in `models/v008/`,
  282 burrow labels, both full videos and the pilot's check kit in
  `checks/female_temporal_pilot_v002/`.
- The collaborator's notes, unedited: [models](handoff_v008/README.md),
  [plan for female tracks](handoff_v008/PLAN.md), [how to check it](handoff_v008/CHECKING.md).
- [How the v008 training labels were made](handoff_v008/TRAINING_LABELS.md): female labels
  from two hand frames plus a Claude VLM (model, prompt and code unknown); male labels revised by a VLM.
- **[Gap bridging vs the female pilot: where they agree, conflict, and how to combine them](handoff_v008/GAP_BRIDGING_VS_PILOT.md)**
- [Reproducing and scaling the pilot](handoff_v008/PILOT_REPRODUCTION.md)
  — `crab predict v008` and `crab tracklets female-pilot` run the frozen `pilot.py` on v008 predictions made here.
- Checks: [identity across gaps](../checks/female_identity_check_v001/README.md) (direction 3;
  `crab review identity-sheets`),
  [burrow labels vs both videos](../checks/burrow_alignment_v001/README.md).
- [Female gap linking (11–30 frame joins after the pilot) and its planted hold-out](../checks/female_gap_link_v001/README.md)
  — `crab bridge female-link`.
- [Gap bridging (male tool, learned S1) run on female tracklets, with its hold-out](../checks/female_gap_bridging_v001/README.md)
  — `crab tracklets female-obs`, `crab bridge`, `crab analyze female-agreement`
  (`jobs/female_gap_bridging_v001.slurm`); durations before and after:
  `crab analyze durations` ([figure](figures/tracklet_durations_gap_bridging.png)).
- Males vs females, before vs after S1 bridging, on the same frames (20400–22399) of both
  cameras with the v008 models: `crab run configs/pipeline/v008_both_sexes_w20400_v001.yaml`, then
  `crab analyze track-figures` (durations, tracks on the video, timelines, what bridging joined;
  PNGs and a summary CSV in the git-ignored run folder).
- Male and female correlation functions on the same window, with male-female cross terms,
  female/male ratios and 95% bands: `crab analyze correlations configs/pipeline/v008_both_sexes_w20400_v001.yaml
  --out DIR`, then `crab analyze correlation-figures DIR`. A port of the
  [October male EDA](analyses/male_particle_eda_v001.md) estimators, with D-028, D-029 and D-031 fixed;
  what each band means is in the module docstring of `src/fiddler_crab/analysis/correlations.py`.
- [A vision-model pass that stays independent of the female labels](handoff_v008/VLM_PLAN.md); step 1, the
  [blind human labelling sample](../checks/female_blind_labels_v001/INSTRUCTIONS.md) — `crab review blind-sample`;
  the interface, calls and scoring — `crab vlm call`, `crab vlm score` (stub model only).

## New-model predictions and optional experimental tracking

- [1,000-frame continuation-threshold / five-missed-frame tests](prediction_grace_tests.md)
  — independent 0.2/0.1 births with 0.05 continuation; no interpolation,
  no fixed count, two final SLPs and a complete raw-candidate audit archive.
- [200-frame centroid-threshold comparison](prediction_threshold_tests.md)
  — timestamped 0.1/0.05 tests against existing 0.2 predictions; no retraining,
  no saved frame chunks, unchanged variable-count body-first tracking.
- [Viewing predictions in the SLEAP GUI or as overlays](VISUALIZING_PREDICTIONS.md)
  — matching video/SLP paths, local relinking, remote-workflow caveats and excerpt options.
- **[Frozen-best prediction run: separate raw poses and optional identities](PREDICTION_V007_BEST.md)**
  — both full videos; new output root; the raw predictions remain independently
  usable even if the body-first identities are discarded.
- **[Standardized v007 dataframe: schema, provenance, and pandas loading](datasets/v007_best_body_first_dataframe_v001/README.md)**
  — **validated and published**: 7,985,830 observations and 260,385 experimental
  tracklets; every source detection and existing ID retained. Includes explicit
  centroid-proxy coordinates, fixed-water annotation and source references.
- [Body-first tracking method, pilot results, and original review plan](BODY_FIRST_TRACKLETS.md)
  — numerical continuity checks passed; scientific identity accuracy remains
  unvalidated. The user explicitly authorized experimental identities.
- [Gap bridging between tracklets: method, outputs and demo results](GAP_BRIDGING.md)
  — experimental post-processing that links tracklets across up to 30 missing frames
  (recovered or interpolated fills, full link audit); validated on the 300- and
  2,000-frame demo clips only. Default since v007: the learned link scorer S1 at
  p ≥ 0.5 (`configs/tracking/gap_bridging_v007.yaml`); the v003 hand cost is
  `--config configs/tracking/gap_bridging_v001.yaml`. Run it as `crab bridge`
  (code in `src/fiddler_crab/bridging/`). See the
  [scaling study](gap_bridging_v007_scaling.md).

## Preliminary male-only analyses

- [In-frame detection counts notebook](analyses/crab_counts_v001.md)
  — per-frame series, 10-second means, land/water and acceptance comparisons,
  with embedded figures and aggregation/data validations.
- [Particle-system exploratory analysis and technical report](analyses/male_particle_eda_v001.md)
  — isolated CPU workflow with known-answer tests, occupancy/pair statistics,
  displacement distributions and temporal correlations; experimental-identity caveats.

## Original-model dataset organization

- **[Completed legacy dataset: status and results](datasets/legacy_native_tracklets_v001/README.md)**
- [Dataframe schema, conservative tracking rules and pandas loading](datasets/legacy_native_tracklets_v001/DATAFRAME.md)
- [Feasibility assessment](datasets/legacy_native_tracklets_v001/ASSESSMENT.md)
- [Proposed dataframe schema](datasets/legacy_native_tracklets_v001/SCHEMA_PROPOSAL.md)
- [Legacy dataset job/log notes](datasets/legacy_native_tracklets_v001/JOBS.md)
- [Original agent handoff / project primer](legacy_dataset_agent_handoff.md)
- [Starting prompt for the dataset agent](legacy_dataset_agent_prompt.md)

The legacy dataset and its old model/prediction/evidence payloads have since
been archived under `archive/v004_legacy/`, mirroring their former project paths.
Historical notes below retain their original schema/provenance descriptions;
prepend that archive prefix for moved artifacts. The original legacy dataset
location now retains only a notice and shared-configuration compatibility link,
not observations. v007 artifacts and raw videos were not moved or modified.

## Tests, lint and continuous integration

- **[Testing, lint, markers and pinned files](TESTING.md)**: how to run each check; the
  `slow`/`golden`/`data`/`gpu` markers; `crab verify` and `legacy/PINS.json`.
- **[Continuous integration](CI.md)**: the GitHub Actions jobs, what CI cannot check (the
  Della run before merging output changes), and the branch protection for `sam`.

## Organization convention

Put future project notes here, with topic/dataset subdirectories as needed.
Use relative Markdown links from each document's actual location. Clearly state
whether code-formatted artifact paths are project-relative or dataset-relative.
Keep dated/job-specific receipts separate from live status claims. Avoid copying
large README texts back into dataset/model/output directories; link here instead.

`organization.json` records the relocated files and their post-edit checksums,
and the finite Slurm job that verified the central documents' local links.
