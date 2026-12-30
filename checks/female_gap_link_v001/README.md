# Female gap linking v001: joins of 11–30 frames after the pilot, with a planted hold-out

Made by `scripts/female_gap_link.py` (tests: `tests/test_female_gap_link.py`).
It reads the whole-video pilot runs in
`checks/female_temporal_v008_cam2_{2,3}_full/` and leaves the frozen `pilot.py`
untouched. Commands:

```bash
STAGE=gaplink sbatch --time=01:30:00 jobs/v008_pilot_cpu.slurm \
  --pilot checks/female_temporal_v008_cam2_2_full --out checks/female_gap_link_v001/Crab_Cam_2_2
# the same with cam2_3 / Crab_Cam_2_3; about 1.5 min of CPU each
```

## What it does

The pilot links up to 10 missed frames, or up to 300 at a labelled burrow.
This step joins a track's last real detection to another track's first real
detection 11–30 frames later. It is one-to-one, in two stages (11–15, then
16–30 missing frames), at cost `distance / r(dt)`, with a margin veto of 0.25
against near-ties.
- **Gate:** `r(dt) = max(6, 1.25 · (r0 + k·√dt))`. It is refitted for each video
  to the 99th-percentile net displacement in unbroken runs of unflagged
  tracks (gap bridging's gate model, refitted).
  - Cam 2_2: k = 4.56. Cam 2_3: k = 7.50. Males (gap bridging, Cam 2_2): 3.73.
- **Fill:** straight line (`link_points.csv.gz`, `kind = link_interp`).
- **Confidence:** `medium` for 11–15 missing frames, `low` for 16–30.
- **Flags:** the pilot's flags are not recomputed. Chains whose tracks carry
  different flags are counted below.
- **Leave-outs:** flicker tracks (15 or fewer real detections) neither join nor
  are joined. The learned S1 scorer and the male skeleton features are not
  used.

## Planted hold-out (5 seeds; 200 plants and 100 decoys per gap length per camera)

Gaps of 11, 15, 20, 25 and 30 frames are cut into long, unflagged tracks. All
other real track endpoints of the video stay in as distractors. A **decoy**
deletes the continuation, so any join from it is false.
- **middle:** the cut is at the middle of the track. The crab has usually
  barely moved: median jump across the gap 1.3–2.0 px.
- **hard:** the cut is where the crab moved most. Median jump 4–10 px.

Pooled over gap lengths, margin 0.25:

| Mode | Gate | Cam 2_2 precision / recall | Cam 2_3 precision / recall | Decoys joined (both) |
|---|---|---:|---:|---:|
| middle | female fit | 1.000 / 0.995 | 1.000 / 0.999 | 2 / 1,000 |
| middle | male sqrt (k 3.73) | 1.000 / 0.990 | 1.000 / 0.982 | 0 / 1,000 |
| middle | pilot linear (≤ 30 px) | 1.000 / 0.996 | 1.000 / 0.991 | 1 / 1,000 |
| hard | female fit | 1.000 / 0.947 | 0.997 / 0.966 | 4 / 1,000 |
| hard | male sqrt | 1.000 / 0.914 | 0.995 / 0.824 | 2 / 1,000 |
| hard | pilot linear | 1.000 / 0.963 | 0.996 / 0.894 | 2 / 1,000 |

Per gap length: `*/holdout_pooled.csv`. Per seed: `*/holdout.csv`.

- **Precision is at or near 1.0 everywhere.** Wrong joins: 0 on Cam 2_2 and
  3–4 in 1,000 hard plants on Cam 2_3. A join of this kind almost never
  lands on another crab.
- **The gate matters for recall when crabs move.**
  - The male gate misses 18% of hard plants on Cam 2_3. The female fit misses
    3%.
  - The pilot's fixed 30 px does slightly better on Cam 2_2 (0.963 against
    0.947) and much worse on Cam 2_3 at 25–30 frames (0.77–0.86).
  - A gate fitted to each video is the only choice that holds up on both.
- **The margin veto matters little.**
  - Cam 2_3, pooled: it removes 1 wrong join from the middle plants and 2
    from the pilot-gate hard plants.
  - It costs up to 5 correct joins in 1,000 (hard plants, female fit: 971 →
    966). On Cam 2_2 it changes at most 1 plant.
  - It vetoes 0 (Cam 2_2) and 4 (Cam 2_3) of the real joins. It is kept at
    0.25 as cheap insurance.
- **Limits:**
  - Plants come from long, unflagged tracks: the easiest crabs.
  - Even hard plants are mostly small moves. Real losses may happen while a
    crab runs, or behind another crab.
  - So these are upper bounds for real joins. The blind labels
    (`checks/female_blind_labels_v001/`, `one_animal` column) are the check on
    real ones.

## Whole videos

| | Cam 2_2 | Cam 2_3 |
|---|---:|---:|
| Joins (medium / low confidence) | 1,197 (262 / 935) | 1,727 (389 / 1,338) |
| Vetoed near-ties | 0 | 4 |
| Chains of 2 or more tracks; longest | 965; 6 tracks | 1,348; 6 tracks |
| Share of real detections in tracks / chains ≥ 10 s | 0.850 → 0.872 | 0.822 → 0.853 |
| Filled frames | 25,019 | 35,714 |
| Chains mixing pilot groups | 199 | 256 |
| of which unflagged + `male_overlap` | 27 | 72 |

- **Mixed chains are the joins to review first.**
  - **Unflagged + `male_overlap` (99 chains):** a clean female track joined to
    one that sits on a male. This could be an identity switch, or a female
    moving away from a male.
  - **Unflagged + `motionless` (180):** a crab that sat still and then moved,
    or junk joined to a crab.
  - `chains.csv` with `links.csv` lists them. `scripts/female_identity_sheets.py`
    can draw them once it is pointed at these joins.
- **The flags of joined chains stay those of the pilot's pieces.** Re-deciding
  flags per chain (for example `motionless` over the whole chain) is a
  separate, later choice.

## Files (per camera)

| File | Content |
|---|---|
| `SUMMARY.json` | gate, displacement quantiles, parameters, whole-video numbers |
| `links.csv` | every chosen pair: `a, b, missing, dist, radius, cost, alt_cost, status, stage, confidence` |
| `chains.csv` | `track, chain, position` for every pilot track (singletons included) |
| `link_points.csv.gz` | straight-line positions for the missing frames of linked pairs |
| `holdout.csv`, `holdout_pooled.csv` | planted hold-out per seed, and pooled |
