# v008 hand-off: where its files live in this repository

[Documentation index](../README.md) · hand-off notes: [README](README.md) ·
[PLAN](PLAN.md) · [CHECKING](CHECKING.md)

The collaborator's hand-off folder (`CRABS/crab_handoff/`, dated 2026-12-23) was
brought in on 2026-12-23. `README.md`, `PLAN.md`, `CHECKING.md` and `SHA256SUMS` in
this folder are unedited copies; their relative paths (`models/`, `burrows/`,
`code/`, `check_kit/`) refer to the hand-off layout and map as below.

| Hand-off path | Repository path | How | In git |
|---|---|---|---|
| `models/{male,female}/{centroid,centered}/best.ckpt` | `models/v008/{male,female}/{centroid,centered}/best.ckpt` | hard link | no (`models/**/*.ckpt`) |
| `models/.../training_config.yaml` | `models/v008/.../training_config.yaml` | copy | yes |
| `Crab_Cam_2_2.mp4`, `Crab_Cam_2_3.mp4` | `crab_vids/` | hard link | no (`*.mp4`) |
| `burrows/BurrowLabels3.slp` | `data/labels/burrows/BurrowLabels3.slp` | copy | yes (exception in `.gitignore`) |
| `check_kit/*` | `checks/female_temporal_pilot_v002/` | copy | yes, except the two answer-key clips (`*.mp4`) |
| `check_kit/answer_key/answer_key_f*.slp` | `checks/female_temporal_pilot_v002/answer_key/` | copy | yes (exception in `.gitignore`) |
| `code/*.py` | `checks/female_temporal_pilot_v002/source/` | copy, frozen (flake8 excludes `*/source/*`) | yes |
| `README.md`, `PLAN.md`, `CHECKING.md`, `SHA256SUMS` | `docs/handoff_v008/` | copy | yes |

- `models/v008/` and `data/labels/burrows/` are the paths `pilot.py` itself
  uses; `checks/female_temporal_pilot_v002/` is the folder it writes.
- **Hard links:** the videos and checkpoints share their bytes with the hand-off
  folder, so no extra space is used and both folders stay complete. **Never edit
  these files in place.** Deleting either name leaves the other intact.
- **Copies:** labelling the answer-key `.slp` files here does not change the
  hand-off originals.
- `.DS_Store` files were not copied.

## Checksums

`SHA256SUMS.repo` lists every file above by repository path, the git-ignored
ones included. To verify, run this from the repository root:

```bash
sha256sum -c docs/handoff_v008/SHA256SUMS.repo
```

- On 2026-12-23 all 52 files of the hand-off's own `SHA256SUMS` matched their
  repository copies.
- The two full videos are not in the hand-off's `SHA256SUMS`; they were added to
  the folder later. They are the videos the v007 work used:
  - `Crab_Cam_2_2.mp4` has the sha256 pinned in
    `demo/crab_cam2_2_middle_300/DEMO_COMPLETE.json`;
  - both have the byte counts recorded in
    `predictions/v007_best_body_first_v001/RUN_MANIFEST.json`.
- Each video is 28,800 frames at 7680×4320 and 30000/1001 fps.
- The README's "Not included: full videos" is out of date; the videos are now
  included.

## What does not come with a clone

The checkpoints, the videos and the two answer-key clips
(`Crab_Cam_2_3.frames_*.mp4`, needed to open the answer-key files in
`sleap-label`) are git-ignored. Copy them from `crab_handoff/` (or the
collaborator) and check them with `SHA256SUMS.repo`.
