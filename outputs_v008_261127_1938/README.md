# v008 predictions: males and females, both full videos, with tracklet IDs

This folder is filled automatically by the v008 Slurm chain (`jobs/v008/`). Each
`<video>.<sex>.FINALIZE_COMPLETE.json` marks one finished video/sex pair; the folder is
complete when all four exist (2 sexes x Crab_Cam_2_2, Crab_Cam_2_3).

## Models

Separate male and female top-down models (centroid + centered-instance), trained
from fresh weights for 75 epochs on the human labels plus the VLM-reviewed labels.
- Male training data: `danlabels.v007.vlm_revised_v003.slp` and `male_vlm_new_v003.slp`.
- Female training data: `female_labels.v002.vlm_revised_v003.slp` and `female_vlm_new_v003.slp`.
- Validation frames: the original human held-out frames plus 1 VLM frame per video (see `DATASETS.json`).
- Checkpoints, including `last.ckpt` for further training, are in `models/v008/<sex>/<role>/`.

Inference runs at native resolution with peak threshold 0.2, no instance cap and
no region masks.

## Files (per sex folder, per video)

| File | Contents |
|---|---|
| `<video>.<sex>.pose.slp` | Every predicted pose. Male nodes: Shell, Shoulder, Elbow, Claw, Arm. Female node: FBody. Includes track IDs. |
| `<video>.<sex>.centroid.slp` | The same detections as single-node centroids from the centroid model, with the same track IDs. |
| `<video>.<sex>.observations.parquet` | The same data as one table, one row per detection. |
| `<video>.<sex>.tracklets.csv` | One row per tracklet: start/end frame, length, why it started and why it ended. |

The SLPs reference the original videos in `crab_vids/` with original frame numbers.

## Tracklets (conservative)

The tracklets use the published `body_first_v001` tracker (`configs/tracking/body_first_v001.yaml`).
- **Body point:** Shell for males (Shoulder used as an optional orientation cue), FBody for females.
- **When an ID continues:** an ID is kept only while the crab is detected in every consecutive frame with an unambiguous match.
- **When a new tracklet starts:** a missed frame, a gap, or an ambiguous pair ends the tracklet. Ambiguity means competitors are within the cost margin. A crab re-emerging from a burrow gets a new ID.
- **Untracked detections:** detections with a body score below 0.5 or that duplicate another detection keep `track_id = None`. They remain in the files.

Tracklet IDs are not unique-animal identities and have not been validated against ground truth.

## Loading everything into one dataframe

```python
from load_dataframe import load_dataframe          # this folder
df = load_dataframe('.')                  # parquet (fast)
df = load_dataframe('.', source='slp')    # same table rebuilt from the .slp files
```

Columns: `video, frame, sex, track_id, instance_score, centroid_x, centroid_y,
centroid_score, <node>_x, <node>_y, <node>_score`. Male rows have NaN in the FBody
columns, and female rows have NaN in the male-node columns.
