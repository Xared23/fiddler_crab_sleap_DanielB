# Pipeline architecture

[Documentation index](README.md) · [Contributing](CONTRIBUTING.md) · [Data policy](DATA.md) ·
[Testing](TESTING.md) · [CI](CI.md)

The shared pipeline turns video into crab tracks, in five stages:

```
                 GPU (Slurm array)                 CPU (`crab run`, one process per run file)
video ──> predict v008 ──┬── female chunks ──> female_pilot ──> female_obs ──> female_bridge ──> female_agreement
          (40-frame npz) └── male chunks ────┘ (frozen pilot)   (obs table)    (learned S1)     (vs pilot links)

raw v007 .predictions.slp, or male chunks ───> male_tracklets ──> male_bridge
                                               (body-first)       (learned S1)

blind-sample strips + human labels ─────────> vlm_calls ──> vlm_score
                                               (2 calls each)  (per flag group, vs the bar)
```

`crab run configs/pipeline/<run>.yaml` runs every configured stage in that
order. A stage runs only when it is stale. See
[Receipts and skipping](#receipts-and-skipping) for when that is.

## Run files

One YAML file per run in `configs/pipeline/`. The format is documented in
`src/fiddler_crab/pipeline/config.py`:
- `run_id`;
- `output_root`, default `outputs/<run_id>`, which is git-ignored;
- `cameras`:
  - `video`;
  - `frames` (half-open);
  - `size`;
  - optionally, inputs made elsewhere: `female_chunks`, `male_chunks`, `female_pilot`, `male_predictions`, `water_regions`;
- `stages`, with their parameters. A stage left out does not run.

| Run file | What it runs | Needs |
|---|---|---|
| `demo300_male_v001.yaml` | male path on the committed 300-frame demo | nothing outside git (CI runs it) |
| `v008_cam2_3_w20400_v001.yaml` | female path on Cam 2_3 frames 20400–24000, reusing the full-video v008 chunks | the video and `predictions/v008_cam2_3/` |
| `female_blind_vlm_stub_v001.yaml` | VLM calls and scoring on the 400 blind strips, stub model | the sample folder (labels and key are in git) |
| `v008_both_sexes_w20400_v001.yaml` | both sexes on frames 20400–22399 of both cameras: female pilot tracks (full-video runs, sliced) and v008 males, each bridged with S1; input of `crab analyze track-figures` and `crab analyze correlations` | the v008 chunks and full-video pilot runs |

Outputs go to `<output_root>/<camera>/<stage>/` and `<output_root>/_run/<stage>/`
for stages that span cameras. `RUN.json` at the root names the run that owns
the folder. `crab run` refuses to write into a non-empty folder without it, or
into one that belongs to another run.

Rerunning `v008_cam2_3_w20400_v001.yaml` on 2026-12-27 took 2 min 51 s of
CPU and peaked at 17.8 GB of memory. Its pilot outputs equal the committed
`checks/female_temporal_v008_cam2_3_pilot_window/`, byte for byte:
`tracks.csv`, `SUMMARY.json`, `review_calls.csv`, and `track_points.csv.gz`
after gunzip. Rerunning it with nothing changed takes 2 s.

## Stages

Each stage is one `crab` command. It runs in-process from the project root,
with project-relative paths. The command is recorded in the stage's receipt.

| Stage | Command | Reads | Writes |
|---|---|---|---|
| `predict_female`, `predict_male` | GPU: `crab predict v008` via `jobs/v008_pilot_predict.slurm` (array, resumable) | video; `models/v008/<sex>/{centroid,centered}` | `<start>.npz` per 40 frames (`frame, slot, kp, kp_scores, cen, cv, instance_score, frames_done`); `RUN_MANIFEST_<start>.json` |
| `female_pilot` | `crab tracklets female-pilot` | both chunk folders; the video; frozen `checks/female_temporal_pilot_v002/source/pilot.py` (sha256-checked) | `tracks.csv`, `track_points.csv.gz`, `SUMMARY.json`, `review_calls.csv`, answer-key clips, overlays |
| `female_obs` | `crab tracklets female-obs` | pilot `tracks.csv`, `track_points.csv.gz` | `observations.parquet` (`fiddler_crab.io.schema.OBS_SCHEMA` + centroid columns), `tracklets.csv`, `INPUT.json` |
| `female_bridge`, `male_bridge` | `crab bridge run` | an observation table; the bridging YAML and its scorer | `links.parquet`, `trajectories.parquet`, `observations.parquet`, `GAP_BRIDGING_COMPLETE.json` |
| `female_agreement` | `crab analyze female-agreement` | `tracklets.csv`; the bridging folder | `agreement.json`: pilot links reproduced, contradicted or open; new links by gap and flags |
| `male_tracklets` | `crab tracklets male` (v007), or `crab tracklets male-v008` when the camera names no `.slp` | raw five-node `.predictions.slp`, or the window's v008 male chunks; `configs/tracking/body_first_v001.yaml` | `observations.parquet` (`OBS_SCHEMA`), `tracklets.parquet` (`TRACK_SCHEMA`), `TRACKLETS_COMPLETE.json`; from an `.slp` also `<video>.tracked.slp` |
| `vlm_calls` | `crab vlm call` | blind-sample `labels.csv` (item ids, image paths); strips if the model needs them | `vlm_calls.parquet`: `item_id` plus `vlm_*` columns only |
| `vlm_score` | `crab vlm score` | `vlm_calls.parquet`; labellers' `labels*.csv`; `_key/KEY.csv` | `agreement.json`: per flag group, coverage, agreement and `not_crab` precision with exact intervals; `hand_to_model` against the bar |

`predict` is the one stage `crab run` does not execute: inference needs a GPU.
`crab run` checks that every chunk of the window exists. If not, it stops
that branch with exit status 2 and prints the `sbatch --array` command that
makes the chunks. A camera that names `female_chunks`, `male_chunks` or
`female_pilot` reuses those folders; the stage that would have made them
becomes a check of them.

## Receipts and skipping

Every stage folder gets `STAGE_COMPLETE.json`
(`src/fiddler_crab/pipeline/receipts.py`). It records:
- the command and its fingerprint;
- digests of external inputs:
  - sha256 for files up to 512 MiB;
  - size plus mtime for the 11 GB videos;
- for each upstream stage, a fingerprint of its receipt's inputs and outputs;
- the sha256 of the package modules the stage runs, plus the frozen pilot for `female_pilot`;
- the digest of every file the stage wrote.

A stage is current when its command, inputs and code match and its outputs are
on disk unchanged. A stale stage's folder is cleared and the command runs
again. Then:
- if its new outputs match the old ones, the stages below keep their receipts;
- if they differ, every stage below runs again.

A failing stage stops the run. `--only STAGE ...` limits what may run, and
`--dry-run` reports without writing.

These receipts are separate from the pinned-file receipts that `crab verify`
checks (`legacy/PINS.json`). Those record what produced the committed
historical results.

## Vision-model check

The plan is in [handoff_v008/VLM_PLAN.md](handoff_v008/VLM_PLAN.md); the code
is in `src/fiddler_crab/vlm/`.
- **Interface.** `interface.VisionModel` is a Protocol: `name`, `prompt_id`,
  `needs_images` and `classify(strip) -> VlmCall`. Strips are the blind
  pictures the human labellers see (`strips.load_strips`). `strips.render_strips`
  draws the same layout for any pilot track. Models are listed in
  `interface.MODELS`.
- **The stub.** The only model so far is `stub`, which answers `unsure` to
  everything, so nothing is automated. A real model is added once we know
  which VLM and prompt made the female training labels, so that the checking
  model can differ from it.
- **Repeats.** Each strip is asked twice. A question with differing answers
  becomes `unsure`.
- **Kept apart from labels.**
  - VLM calls live only in `vlm_calls.parquet`, where every column but
    `item_id` is `vlm_*`.
  - `read_labels` refuses a labels file that has such columns, and
    `write_calls` refuses to write over a labels file.
  - `side_by_side` joins the two only for scoring.
- **Scoring.** `agreement.score` scores the calls one flag group at a time.
  - A group goes to the model only when the lower end of the exact 95%
    interval on `not_crab` precision reaches the bar set in advance (0.95).
  - With no mistakes, that needs at least 72 `not_crab` calls in the group,
    since 0.025^(1/72) = 0.950.
  - Every `unsure` call still goes to a person.
  - With two labellers' files, `human_ceiling` gives human-to-human agreement.

## Package layout

```
src/fiddler_crab/
  cli.py            `crab`: verify, run, bridge (passthrough) and the two-word script commands
  paths.py          PROJECT_ROOT
  io/               receipts (sha256, atomic JSON, pinned-file lockfile), schema (NODES, OBS/TRACK schemas)
  predict/v008.py   v008 top-down inference in chunks; chunk loading; pilot input tables
  tracklets/        body_first (tracker), male (.slp -> tables), male_v008 (chunks -> tables), female_pilot, female_obs
  bridging/         score-based gap bridging: candidates, features, scorer, hold-out, compare, export, ...
  analysis/         female_agreement, durations, track_figures, correlations, correlation_figures
  review/           blind_sample, identity_sheets, burrow_alignment
  vlm/              interface, calls, stub, strips, agreement
  pipeline/         config (run files), stages (what each runs), receipts, runner, cli (`crab run`)
legacy/             frozen code that produced committed results; never edited or re-run (legacy/README.md)
configs/            tracking/ (tracker and bridging YAMLs, link scorers), pipeline/ (run files)
jobs/               Slurm: v008_pilot_predict (GPU), pipeline_run (CPU), run_tests, study jobs
tests/              one folder per package part; fixtures/ (small committed inputs); frozen.py (golden loader)
```

Several package modules are copies of pinned code that now lives in
`legacy/scripts/`. Golden tests hold each copy to the original
([legacy/README.md](../legacy/README.md), "Packaged copies").
