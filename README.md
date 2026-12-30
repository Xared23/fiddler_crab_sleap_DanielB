# Fiddler crab SLEAP

Tracking every fiddler crab in 8K field video of a mudflat (7680×4320 px,
29.97 fps), males and females separately, over whole 16-minute videos.

<<<<<<< HEAD
- **[Current: v008 models and female tracking](docs/V008_MODELS.md)** ([plan](docs/female_tracking/PLAN.md), [checks](docs/female_tracking/CHECKING.md))
- [Project overview](docs/PROJECT.md)
- [2,000-frame v007 collaborator demo](demo/crab_cam2_2_middle_2000/README.md)
- [Paused training, saved models, and how to resume](docs/RESUME_V007_TRAINING.md)
- [Original-model dataset notes](docs/datasets/legacy_native_tracklets_v001/README.md)
=======
The pipeline turns video into crab tracks in five stages, all run through one
command, `crab`, from the package in `src/fiddler_crab/`:
>>>>>>> origin/sam

```
video ──> predict ──> tracklets ──> gap bridging ──> vision-model check ──> analysis
          (SLEAP)     (male body-first;  (learned link    (interface and       (durations,
                       female pilot)      scorer, S1)      scoring only)        figures)
```

1. **Predict.** SLEAP top-down models find each crab and place its body
   points: five for males (Shell, Shoulder, Elbow, Claw, Arm), one for females
   (FBody). Inference runs on a GPU under Slurm.
2. **Tracklets.** Detections are linked frame to frame into short, reliable
   pieces. Males use a body-first tracker. Females use the collaborator's
   frozen pilot tracker, which also flags suspect tracks (`flicker`,
   `motionless`, `weak`, `male_overlap`).
3. **Gap bridging.** A learned scorer (S1) joins tracklets of the same crab
   across gaps of up to 30 frames (1 s).
4. **Vision-model check.** An interface, a stub model and an agreement scorer
   against blind human labels. No real model is connected yet.
5. **Analysis.** Track durations, and figures of males against females and of
   tracks before and after bridging.

## Status

| Part | State |
|---|---|
| Prediction, tracklets, gap bridging | working on both sexes, both cameras, whole videos |
| Accuracy | not yet measured against ground truth: no track identity has been checked by hand, and the female detector's training labels were mostly made by a vision model ([how the labels were made](docs/handoff_v008/TRAINING_LABELS.md)) |
| Vision-model check | interface and scorer only; the 400 blind human labels it is scored against are not yet filled in |

## Quick start

Needs [uv](https://docs.astral.sh/uv/) and Python 3.11–3.13. The quick start
needs no video, model or GPU.

```bash
git clone https://github.com/Xared23/fiddler_crab_sleap_DanielB.git
cd fiddler_crab_sleap_DanielB
git switch sam                     # the shared integration branch
uv sync                            # .venv with the package, `crab` and the dev tools

.venv/bin/crab run configs/pipeline/demo300_male_v001.yaml
```

This runs the male path on the committed 300-frame demo (Crab_Cam_2_2, v007
predictions) in about 25 s: 1,181 tracklets, 822 links, 359 trajectories.
Results land in the git-ignored `outputs/demo300_male_v001/Crab_Cam_2_2/`:

| Folder | Main files |
|---|---|
| `male_tracklets/` | `observations.parquet`, `tracklets.parquet`, `Crab_Cam_2_2.tracked.slp` |
| `male_bridge/` | `links.parquet` (every candidate link and its decision), `trajectories.parquet` |

Run it again and both stages are skipped, because their receipts
(`STAGE_COMPLETE.json`) are current. `crab run --dry-run <run file>` reports
each stage's state without running anything.

Then check the install:

```bash
.venv/bin/pytest -n 4 -m "not data and not gpu"   # the tests CI runs
.venv/bin/crab verify                             # pinned files match their recorded sha256
```

The repository history is large (about 1.2 GB), because older outputs were
committed before the [data policy](docs/DATA.md).

## Usage

`crab -h` lists every command; `crab <group> -h` lists a group's commands.

| Group | Does |
|---|---|
| `crab run` | every stage of a run file, skipping stages that are up to date |
| `crab predict` | v008 SLEAP inference over a window, in resumable 40-frame chunks (GPU) |
| `crab tracklets` | male tracklets (`male`, `male-v008`), the female pilot (`female-pilot`), female observation tables (`female-obs`) |
| `crab bridge` | gap bridging: `run`, plus fitting, sweeps and comparisons of the scorer |
| `crab analyze` | durations, female agreement with the pilot, track figures, male/female correlation functions and their figures |
| `crab review` | blind labelling strips, identity sheets and burrow overlays for people to check |
| `crab vlm` | vision-model calls and their scoring (stub model only) |
| `crab verify` | checks every pinned file against its recorded sha256 |

### Run files

A run is one YAML file in `configs/pipeline/`. It names the cameras, video,
frame window, the inputs made elsewhere, and the stages to run with their
settings. The format is in [Architecture](docs/ARCHITECTURE.md#run-files).

| Run file | Runs | Needs beyond git |
|---|---|---|
| `demo300_male_v001.yaml` | male path on the 300-frame demo | nothing |
| `v008_cam2_3_w20400_v001.yaml` | female path on Cam 2_3, frames 20400–24000 | the video and v008 female and male chunks |
| `v008_both_sexes_w20400_v001.yaml` | both sexes on both cameras, frames 20400–22399; feeds `crab analyze track-figures` and `crab analyze correlations` | the v008 chunks and full-video pilot runs |
| `female_blind_vlm_stub_v001.yaml` | vision-model calls and scoring with the stub model | the blind-sample strips |

Videos (`crab_vids/`), model checkpoints (`models/**/*.ckpt`) and predictions
(`predictions/`) are not in git; see [Data policy](docs/DATA.md).

### On Della

Run anything heavier than the demo under Slurm, from the repository root:

```bash
mkdir -p logs/pipeline
sbatch jobs/pipeline_run.slurm configs/pipeline/v008_both_sexes_w20400_v001.yaml   # CPU stages
```

`crab run` does not run GPU inference. When a window's prediction chunks are
missing, it stops with exit status 2 and prints the
`sbatch --array ... jobs/v008_pilot_predict.slurm` command that makes them. A
full-video female pilot stage needs `--mem=190G`. On a login node, limit
threads (`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`) and run
tests with `-n 4`. The full suite, including data and GPU tests, runs with
`sbatch jobs/run_tests.slurm` ([Testing](docs/TESTING.md)).

## Layout

```
src/fiddler_crab/   the package: io, predict, tracklets, bridging, vlm, review, analysis, pipeline, cli
configs/            run files (pipeline/) and tracker and bridging settings (tracking/)
jobs/               Slurm templates
tests/              pytest suite; markers `data`, `gpu`, `golden`, `slow`
docs/               documentation (index: docs/README.md)
demo/               committed demo clips' predictions and reference outputs
checks/             committed results of studies and the hand-off's check kit
legacy/             frozen, byte-identical older code; never edited or re-run
outputs/            run outputs (git-ignored)
```

## Contributing

Work on a feature branch and open a pull request into `sam`; CI must pass and
the other person reviews it. Never edit pinned files (the ones `crab verify`
checks), anything in `legacy/`, or the frozen `*/source/*` copies. See
[Contributing](docs/CONTRIBUTING.md) and [continuous integration](docs/CI.md).

## Documentation

- **[Documentation index](docs/README.md)**: every note, by topic.
- [Architecture](docs/ARCHITECTURE.md): stages, the tables each reads and writes, receipts.
- [Data policy](docs/DATA.md), [Testing](docs/TESTING.md), [CI](docs/CI.md).
- [Project overview](docs/PROJECT.md).
- [The v008 hand-off](docs/handoff_v008/README.md): models, the female plan and how to check it.
- [Gap bridging](docs/GAP_BRIDGING.md).
- Demos: [2,000 frames](demo/crab_cam2_2_middle_2000/README.md),
  [300 frames](demo/crab_cam2_2_middle_300/README.md) (the gap-bridging reference set).
