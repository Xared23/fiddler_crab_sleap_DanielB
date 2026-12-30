# Burrow labels against both full videos

The hand-off checked its 282 burrow labels (`data/labels/burrows/BurrowLabels3.slp`)
by eye on one Cam 2_3 frame. It asked for the same check on Crab_Cam_2_2 before
scaling up there (docs/handoff_v008/PLAN.md, "Next steps" 4).

**What was run:**

```bash
STAGE=burrows sbatch jobs/v008_pilot_cpu.slurm --video crab_vids/<video>.mp4 --out checks/burrow_alignment_v001/<video>
```

This uses `scripts/burrow_alignment_check.py`, which calls the frozen pilot's own
`burrow_alignment` on 60-frame windows at frames 0, 7200, 14400, 21600 and 28710
of each video. Per window, `ALIGNMENT.json` records:
- the shift (within ±120 px) that makes the labelled points darkest;
- that shift's z-score against all shifts;
- the z-score of zero shift.

Each `f<frame>/` folder holds the pilot's overlays, drawn with **no shift**.

| Video | Frame | Darkest shift (px) | z at that shift | z at zero shift |
|---|---:|---|---:|---:|
| Cam 2_3 | 0 | (−8, −8) | 9.9 | 6.7 |
| Cam 2_3 | 7200 | (−9, −6) | 9.7 | 7.1 |
| Cam 2_3 | 14400 | (−9, −7) | 9.8 | 7.0 |
| Cam 2_3 | 21600 | (−6, −9) | 9.7 | 7.8 |
| Cam 2_3 | 28710 | (−6, −13) | 9.6 | 6.2 |
| Cam 2_2 | 0 | (−6, −2) | 9.7 | 9.1 |
| Cam 2_2 | 7200 | (−8, −2) | 9.7 | 8.7 |
| Cam 2_2 | 14400 | (−8, −5) | 9.5 | 7.9 |
| Cam 2_2 | 21600 | (−8, −6) | 9.7 | 7.7 |
| Cam 2_2 | 28710 | (−9, −9) | 9.9 | 6.5 |

- **Zero shift fits both videos throughout.**
  - Its darkness z-score is 6–9 at every time point, far above a random
    placement.
  - The darkest shift stays within a few pixels, about (−8, −7), from the
    start of Cam 2_2 to the end of Cam 2_3. That is the size of the (−7, −9)
    the hand-off fitted and rejected by eye, so the cameras did not move.
- **By eye** (Claude, 2026-12-23): on the zoom overlays at frames 0 and 28710 of
  both videos, the zero-shift circles sit on the burrow holes. A few circles
  fall on smooth ground, consistent with burrows closed or flooded at that time.
  This covers one central region per frame, not the whole field.
- **Conclusion:** the labels can be used without a shift on both videos. That
  meets the hand-off's precondition for running the pilot on Crab_Cam_2_2.
