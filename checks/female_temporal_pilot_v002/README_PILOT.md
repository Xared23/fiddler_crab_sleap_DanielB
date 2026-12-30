# Female tracking pilot: what was done, and what you need to do

Video Crab_Cam_2_3, frames 20400–23999 (2 minutes). Written 2026-12-16.

**Where it stands.** Your four-step pipeline runs end to end and gives much longer tracks. Whether it finds
females *more accurately* is not known yet. That needs a human answer key, which is your main job below.

## What you need to do

### 1. Label the females in two frames (most important)

Run each of these in a terminal. Each file opens on the frame to label.

```
sleap-label /Users/db8682/Downloads/Python_Projects/female_temporal_pilot_v002/answer_key/answer_key_f020928.slp
sleap-label /Users/db8682/Downloads/Python_Projects/female_temporal_pilot_v002/answer_key/answer_key_f021600.slp
```

The model's female suggestions (154 and 162) are already shown. They include many mistakes on purpose.

| You see | Do this |
|---|---|
| A suggestion that is a female | Double-click it |
| A female with no suggestion | Right-click on its body and add an instance, or press Cmd+I and drag the point there |
| A crab that might be a female, but you can't tell | Add it as above, then with it selected press **Cmd+0** ("New Track") |
| A male, or not a crab | Nothing. Leave the suggestion alone |

- **No track = female. Any track = unsure.** Unsure crabs are left out of the score.
- Scan the whole frame, not only the suggestions. Females the model missed are what we most need to count.
- You can step to nearby frames to see whether something moves, but only label the frame that opened
  (78 in the first file, 60 in the second).
- Save with Cmd+S, in place.

### 2. Go through the suspicious tracks

Open `review_calls.csv` beside the pictures in `review/`. Each CSV row names its picture, and its row in that picture.
In `your_call`, type `not` (not a crab), `male`, `female`, or leave it blank if you can't tell.

| Pictures | Tracks | What they are |
|---|---|---|
| `motionless_01`–`06` | 61 | Stayed within 4 px for at least 10 s |
| `weak_01`–`05` | 54 | Lasted at least 5 s, but the model was rarely confident |
| `male_01`–`14` | 157 | The male model sees a crab in the same place |

Do `motionless` and `weak` first. For `male`, the default is already "remove", so you only need to type `female`
where that is wrong. In the pictures, red circle = model detection, yellow circle = position filled in by the
tracker, blue X = male model's shell point.

### 3. Tell me when you're done

I'll run the scorer, or you can:

```
cd /Users/db8682/Downloads/Python_Projects/female_temporal_pilot_v002
~/.local/share/uv/tools/sleap/bin/python -I answer_key.py score . answer_key/answer_key_f020928.slp answer_key/answer_key_f021600.slp
```

It compares the old v008 output with each pipeline step, so we can see which steps help and which hurt.

## What was done

| Your step | What the pilot does | Result |
|---|---|---|
| 1. Lower threshold | A track must start at score 0.20 or more, then can continue down to 0.05 | 158 raw detections per frame, up from 110. The tracker keeps 138 of them |
| 2. Fill flickers | Gaps of up to 10 frames are filled in and marked `interp` | 30,733 positions filled (8.5 per frame) |
| 3. Flag motionless tracks | Flagged for review, never deleted automatically | 61 tracks, 12.9 detections per frame |
| 4. Compare with males | Flagged if a male detection is within 21.5 px in at least half the track's frames | 245 tracks, 6.8 detections per frame (157 in the pictures; the rest are very short) |
| Burrows | Within 25 px of a labeled burrow, a track may vanish for up to 10 s and resume | 638 gaps joined. 18 motionless and 15 weak tracks sit at a burrow |

**Track length.** The old tracker made 16,553 pieces, half of them 2 frames or shorter. The pilot makes 2,246, with a
median of 31 detections; 84% of detections are now in tracks of 10 s or longer. Longer does not prove that a track
follows the same crab throughout. That has not been checked.

**The 21.5 px male distance** comes from the data: distances to the nearest male cluster around 9 px, and there is a
clear dip at 21 px (`male_female_distance_hist.png`).

## What changed after looking at the first version (v001)

- **Burrows:** v001 shifted the burrow labels by (−7, −9) px, and the picture showed that moved them off the holes.
  v002 uses your labels unshifted (`burrows_overlay_zoom.jpg`).
- **Males:** v001 split these into "likely" and "unclear" by whether the claw was detected. On the sheets I viewed,
  many "unclear" ones also looked male, so v002 uses one group.
- **Motionless:** v001 required 30 s and caught only 16 tracks. v002 uses 10 s.
- **Weak tracks** are a new group, for low-confidence junk that the motionless rule misses.

## Limits to keep in mind

- **Motionless does not mean "not a crab".** At least one flagged track (1333) looks to me like a real crab sitting at
  a burrow. This is why step 3 needs your eyes.
- **The settings are my choices for a pilot,** not tuned values (the 21.5 px distance is the exception).
- **Two frames from one video is a small test.** It can show a large effect, not a small one.
- **The suggestions can bias you** toward what the model already found, so the full-frame scan matters.
- **Burrow labels** come from a different clip. They line up well by eye in the zoomed area, but I did not check each one.
- **The male comparison** uses the 75-epoch male model, not the newer 200-epoch one.
- **The scorer was tested** using VLM labels as a stand-in and through SLEAP's own commands. Those test numbers
  only show that the code works. They are not a result.

## Files

On Della, under `/scratch/gpfs/WBIALEK/db8682/fiddler_crab_sleap/checks/`:
`female_temporal_pilot_v001/` (low-threshold predictions, first version) and `female_temporal_pilot_v002/` (current).
Jobs: predictions 18890575, v001 tracking 18890576, v002 tracking 19844461. All completed. No existing labels, models
or outputs were changed.

In this folder: `tracks.csv` (one row per track, with flags), `track_points.csv.gz` (every position),
`SUMMARY.json` (settings and counts), `pilot.py`, `answer_key.py`, `test_tracker.py`.
Ignore the `female_temporal_pilot_v001` folder on this Mac; v002 replaces it.
