# Project documentation and notes

All canonical project README/Markdown notes live in this `docs/` directory.
The project-root and dataset-root README entry points are short navigation
pointers, not duplicate copies of the notes. Dependency documentation and hidden
agent/tool configuration are deliberately excluded from this reorganization.

## Active data, archive, and collaborator demo

- **[Current data inventory, v004 archive, 300-frame demo and Git diagnosis](demo/PREPARATION.md)**
  — v004 payloads archived with unchanged hashes; v007 remains active. The
  native-resolution Cam 2_2 sample uses original frames 14250–14549. Narrow
  demo ignore exceptions are authorized/applied; no staging, commits, pushes
  or branch/remote changes have been made.
- [Demo bundle instructions](../demo/crab_cam2_2_middle_300/README.md)
  — require the bundle's `DEMO_COMPLETE.json` before using generated payloads.
- **[2,000-frame collaborator demo](demo/REPLACEMENT_2000.md)** — original frames
  13410–15409 in lossless video chunks ([bundle instructions](../demo/crab_cam2_2_middle_2000/README.md)).
  On `sam` it is added beside the 300-frame demo, which stays the gap-bridging
  reference set (golden tests, hold-out sweeps); its frames 14250–14549 are
  row-identical to the 300-frame demo.

## Current training and available models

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
- **[Gap bridging vs the female pilot: where they agree, conflict, and how to combine them](handoff_v008/GAP_BRIDGING_VS_PILOT.md)**
- [Reproducing and scaling the pilot](handoff_v008/PILOT_REPRODUCTION.md)
  — `scripts/v008_pilot_runner.py` runs the frozen `pilot.py` on v008 predictions made here.
- Checks: [identity across gaps](../checks/female_identity_check_v001/README.md) (direction 3),
  [burrow labels vs both videos](../checks/burrow_alignment_v001/README.md).
- [Female gap linking (11–30 frame joins after the pilot) and its planted hold-out](../checks/female_gap_link_v001/README.md)
- [Gap bridging (male tool, learned S1) run on female tracklets, with its hold-out](../checks/female_gap_bridging_v001/README.md)
  — `scripts/female_gap_link.py`.
- [A vision-model pass that stays independent of the female labels](handoff_v008/VLM_PLAN.md); step 1, the
  [blind human labelling sample](../checks/female_blind_labels_v001/INSTRUCTIONS.md) — `scripts/female_blind_sample.py`.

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
  `--config configs/tracking/gap_bridging_v001.yaml`. See the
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

## Tests and lint

- Lint is defect-class only (`.flake8`: pyflakes F-codes, syntax and
  meaning-changing indentation errors; layout codes are not enforced).
  Provenance snapshots under `*/source/` are frozen and excluded.
  Run `python -m flake8 --count .` from the project root; it must print `0`.
- The full suite is `pytest tests`. On a login node a single process is
  killed after about 25 CPU-minutes, so either submit `mkdir -p logs/tests &&
  sbatch jobs/run_tests.slurm` or run it as two processes with
  `OMP_NUM_THREADS=1`: `tests/test_gap_bridging_*.py` (about 2 min) and the
  remaining files (about 1 min).
- Tests that need inputs present only in the original owner's tree
  (`danlabels.v007.slp`, `clip_cam2_8k.mp4`, the legacy tracklets config)
  skip themselves when those files are absent; the v007 preflight job sets
  `CRAB_REQUIRE_V007_INPUTS=1` so its gate still fails hard.

## Organization convention

Put future project notes here, with topic/dataset subdirectories as needed.
Use relative Markdown links from each document's actual location. Clearly state
whether code-formatted artifact paths are project-relative or dataset-relative.
Keep dated/job-specific receipts separate from live status claims. Avoid copying
large README texts back into dataset/model/output directories; link here instead.

`organization.json` records the relocated files and their post-edit checksums,
and the finite Slurm job that verified the central documents' local links.
