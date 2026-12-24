# Reproducing and scaling the female temporal pilot

[Documentation index](../README.md) · [Hand-off plan](PLAN.md) ·
[Checking](CHECKING.md) · [Gap bridging vs the pilot](GAP_BRIDGING_VS_PILOT.md)

The hand-off's `pilot.py` is a reference implementation tied to its original
cluster. This page covers running it here, unchanged, on v008 predictions made
in this repository. It addresses three hand-off directions:
- reproduce the pilot (corroboration);
- re-run the male predictions with the 200-epoch model (direction 4);
- scale to the whole of Crab_Cam_2_3 (direction 4).

## How it runs

`scripts/v008_pilot_runner.py` keeps
`checks/female_temporal_pilot_v002/source/pilot.py` frozen. It supplies only the
pieces the pilot's docstring says must be replaced:

| Pilot dependency | Supplied by the runner |
|---|---|
| `v008_pipeline.p_model` | `models/v008/<sex>/<centroid, centered>` |
| `v008_pipeline.outputs_to_arrays` | `outputs_to_arrays`: one row per valid centroid slot, with `frame, slot, kp, kp_scores, cen, cv, instance_score` |
| Full-video male `observations.parquet` | `male_table`, from this repository's v008 male run at peak threshold 0.2 |
| Full-video female `observations.parquet` at 0.2 (baseline) | `female_baseline_table`: the ≥ 0.2 subset of the 0.05 run, with FBody blanked where its peak value is below 0.2 (exact; see below) |
| `ROOT`, `VIDEO`, `OUT`, `START`, `STOP`, `AK_FRAMES` | set by `configure_pilot`; `OUT/predict_chunks` links to the female prediction folder |

The production tracker's `track_id` is not available here, so the pilot's
"baseline fragmentation" fields come out empty for these runs.

```bash
mkdir -p logs/v008_pilot
# GPU: whole video, one array per sex (8 tasks of 3,600 frames; resumable 40-frame chunks)
SEX=female THRESHOLD=0.05 VIDEO=crab_vids/Crab_Cam_2_3.mp4 START=0 STOP=28800 SPAN=3600 \
  OUT=predictions/v008_cam2_3/female_t005 sbatch --array=0-7 --time=02:00:00 jobs/v008_pilot_predict.slurm
SEX=male THRESHOLD=0.2 VIDEO=crab_vids/Crab_Cam_2_3.mp4 START=0 STOP=28800 SPAN=3600 \
  OUT=predictions/v008_cam2_3/male_t020 sbatch --array=0-7 --time=02:00:00 jobs/v008_pilot_predict.slurm
# CPU: the pilot's track stage on any 40-frame-aligned window of those predictions
STAGE=track sbatch jobs/v008_pilot_cpu.slurm --video crab_vids/Crab_Cam_2_3.mp4 --start 20400 --stop 24000 \
  --out checks/female_temporal_v008_cam2_3_pilot_window \
  --female-chunks predictions/v008_cam2_3/female_t005 --male-chunks predictions/v008_cam2_3/male_t020
```

Tests: `tests/test_v008_pilot_runner.py`. These include the hand-off's own
`test_tracker.py`, run against the frozen copy.

## Smoke test (frames 20910–20949, one A100 80 GB)

| Check | Result |
|---|---|
| Female detections at 0.05 vs the hand-off's (`answer_key_prefill.json`, frame 20928) | 154 vs 154; position and score differences **0.0** |
| Female at 0.2 vs the ≥ 0.2 subset of the 0.05 run (40 frames) | 4,469 vs 4,469 detections with identical centroids; FBody within 0.0005 px; no FBody blanked in either |
| Male v008 (200 epochs) at frame 20928 vs the pilot's older male model | 178 vs 186 detections; 181.6 per frame over 40 frames (the pilot window averaged 188.9) |
| Speed | 34–37 s per 40 frames, model load included (about 0.9 s per frame). The hand-off's 2.5 s/frame figure includes start-up |

So a separate 0.2 female run is not needed, which saves about 7 GPU-hours per
video.

## Reproduction of the pilot window (frames 20400–23999)

This is `checks/female_temporal_v008_cam2_3_pilot_window/`, made from the
full-video predictions below (Slurm 20558596, 2 min CPU). It is compared with
the hand-off's `checks/female_temporal_pilot_v002/`.

| | Hand-off | Here |
|---|---:|---:|
| Female detections per frame, 0.05 / 0.2 | 158.0 / 109.9 | 158.0 / 109.9 |
| Tracks; median real detections; share of detections in tracks ≥ 10 s | 2,246; 31; 0.838 | identical |
| Track geometry and every track point (`tracks.csv`, `track_points.csv.gz`) | | **identical** |
| Interpolated points; burrow joins | 30,733; 638 | identical |
| `flicker`; `at_burrow` | 813; 184 | identical |
| Male model | v008, older checkpoint | v008, 200 epochs |
| Male detections per frame | 188.9 | 188.5 |
| Male distance (histogram valley + 0.5) | 21.5 px | 22.5 px |
| `male_overlap` tracks | 245 | 276 (206 in both, 39 only in the hand-off, 70 only here) |
| `motionless`; `weak` | 61; 54 | 63; 53 |
| Review rows (motionless / weak / male) | 61 / 54 / 157 | 63 / 53 / 173 |
| Burrow fit (darkest shift; z there; z at zero shift) | (−7, −9) | (−7, −9); 9.7; 7.3 |

- Everything that depends only on the female model, the burrows and
  `pilot.py` reproduces exactly. That covers detections, tracking, gap filling,
  burrow joins and `flicker`.
- **The male model alone changes about a third of the `male_overlap` flags.**
  The two males-per-frame counts are nearly equal, so the change comes from
  which males are found and where, not from how many. Versions D–F of the
  answer-key score inherit this. Score them with the male model that will be
  used in production (the 200-epoch one), and treat male-overlap results as
  specific to that model.
- The hand-off's `review_calls.csv` and pictures were made with the older male
  model. A reviewer using the 200-epoch model's flags should use
  `checks/female_temporal_v008_cam2_3_pilot_window/review/` and its
  `review_calls.csv`.
