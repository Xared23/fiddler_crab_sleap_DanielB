# Identity check of pilot female tracks across gaps (direction 3)

Hand-off direction 3 asks for a check that long tracks stay on one crab,
"especially across gaps that were filled in or joined at a burrow"
(docs/handoff_v008/PLAN.md).

**Source:** the pilot's own tracks, `checks/female_temporal_pilot_v002/`
(Crab_Cam_2_3, frames 20400–23999).

**Made by:**

```bash
STAGE=identity sbatch jobs/v008_pilot_cpu.slurm --pilot checks/female_temporal_pilot_v002 \
    --video crab_vids/Crab_Cam_2_3.mp4 --out checks/female_identity_check_v001
```

This uses `scripts/female_identity_sheets.py` with seed 0 and 8 gaps per kind;
the settings are in `PARAMS.json`.

**Which gaps were sampled:** only gaps on tracks lasting at least 30 s with no
flag (not `motionless`, `weak`, `male_overlap` or `flicker`), split into three
kinds:

| Kind | Missing frames | Handled by the pilot as | Eligible | Sampled |
|---|---|---|---:|---:|
| `fill` | 5–10 | straight-line interpolation | 332 | 8 |
| `burrow` | 11–60 | burrow join, not filled | 193 | 8 |
| `burrow_long` | > 60 (more than 2 s) | burrow join, not filled | 57 | 8 |

The window has 638 burrow joins over all tracks.

**How to read a sheet:** one row per gap, with tiles in time order: 15 frames
before, the gap's ends and middle, and 15 frames after.
- Red circle: this track, real detection.
- Yellow circle: this track, interpolated position.
- Cyan circle: another pilot track at that frame.
- "absent": the track has no point at that frame. The crop then stays at the
  track's last real position.

## Provisional calls

These calls were made by Claude by eye from the sheets on 2026-12-23. They are a
machine look, not a person's review. They are in `events.csv` as
`claude_call` and `claude_notes`; the `verdict` and `notes` columns are left
for a human reviewer.

| Kind | same | plausible | uncertain | different |
|---|---:|---:|---:|---:|
| fill | 8 | | | |
| burrow (11–60) | 7 | | 1 | |
| burrow_long (> 60) | 1 | 4 | 1 | **2** |

What the sheets show:

1. **Fills hold.** In every sampled 5–10-frame fill, the crab sits still and
   the straight-line fill stays on it.
2. **Short burrow joins are detector misses, not retreats.** In 7 of the 8
   sampled 11–60-frame joins, the object stays visible and still while the
   track is "absent". The burrow rule mostly bridges a still crab that the
   detector loses, which is the same finding as gap bridging's audit of male
   gaps (docs/GAP_BRIDGING.md).
3. **Long burrow joins can switch to a male.**
   - Track 28 (262 frames): before the gap the track sits on a dark burrow
     hole. A male with a yellow major claw then occupies the burrow, and the
     track resumes on the male.
   - Track 17 (121 frames): the same thing happens, and the track resumes on
     the male's yellow claw (a 21 px jump).
   - Track 17 has `male_overlap_frac` 0.00. The male's claw is more than
     21.5 px from its Shell point, so the Shell-distance rule cannot see it.
   - Track 17's sampled fill (frame 21873) is on the same yellow blob, and
     track 117's crab also shows a large white claw. So some unflagged
     "female" tracks follow **male major claws**.
4. **Not checked here:** swaps between two females, contested links, and gaps
   on flagged tracks.

## What this suggests (untested)

- Count only real-to-real burrow joins of at most about 60 frames as
  identity-preserving. Report longer joins as their own class until more are
  checked.
- Add a male **Claw** test to `male_overlap`: a female detection near a male's
  Claw node, not only near its Shell. Then check it against the answer key and
  `review_calls.csv`.
- A person should go through `events.csv` (fill in `verdict`). With 8 per
  kind, two errors in `burrow_long` could mean anything from about 3% to 65%
  of such joins (95% binomial interval).
