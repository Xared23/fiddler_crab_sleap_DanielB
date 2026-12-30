# Plan: from flickering female detections to reliable tracks

[Documentation index](../README.md) · [How to check it](CHECKING.md) · [Models](../V008_MODELS.md)

Paths are project-relative. Written 2026-12-23.

## The problem

Run frame by frame at the default threshold (0.2), the female model gives two kinds of errors, and its output
breaks into tiny pieces:
- **False positives:** mud, shells and burrow rims that look like a small crab. Some of these sit in the same spot
  for the whole video.
- **False negatives:** real females scored just under the threshold. These blink in and out ("flicker").
- **Tiny tracks:** our old tracker never bridged a gap. Over 2 minutes of one video it made 16,553 track pieces, and
  half of them were 2 frames or shorter.

The male model is in much better shape, so the plan uses it as a reference.

## The idea, in the project lead's words

> (1) we run the female crabs on a lower threshold, to avoid flickers--we want consistent tracklets that are longer.
> (2) we merge tracklets which should be contiguous but are separated by a flicker via interpolation, i.e. flagging
> frames that clearly missed a label in the context of neighboring frames. (3) we remove the bad tracklets, meaning
> non-crabs, by noting the ones that do not move at all, flagging them, and then a combination of human and VLM
> checking can ensure that they are in fact bad tracklets. (4) once we have gotten rid of bad tracklets, only sex is
> the issue. We cross-reference with the male model--we find instances where the male and female model estimate a
> crab at the same position, with an error tolerance set by average crab sizes. Since females are smaller and the
> male model seems not to pick up false positives where it picks up a female often, I'm hoping that flagging in this
> way will allow me to remove female labels that correspond to a crab which has already been labeled a male.

On top of this: **use the hand-labeled burrow positions.** Burrows are where look-alike false positives sit, and
where real crabs vanish and reappear.

## The steps, as built in the pilot

The pilot ran on **Crab_Cam_2_3, frames 20400–23999 (2 minutes)**. The code is
`checks/female_temporal_pilot_v002/pilot.py`; synthetic tests are in `test_tracker.py` next to it. v002 reuses the
predictions made by v001 (`checks/female_temporal_pilot_v001/`, which also holds the `predict` job script). All numbers below are pilot choices, not tuned values. The one exception is the male
distance in step 5, which came from the data.

### Step 1. Predict at a low threshold

Run the female models (`models/v008/female`) at peak threshold **0.05**, with no limit on the number of crabs.
- This gives 158 detections per frame, up from 110 at 0.2.
- Most of the extra ones are junk. The next step decides which to keep.

### Step 2. Link detections into tracks, using two thresholds

Go through the frames in order, and match each frame's detections to the tracks already running.
- **Matching:** the best one-to-one pairing by distance.
- **Match radius:** 12 px between consecutive frames.

| Rule | Value |
|---|---|
| A track can only **start** from a detection scored at least | 0.20 (the old default) |
| Once started, it can **continue** through detections scored at least | 0.05 |

Weak detections are therefore kept only when they continue a confident track. Weak junk on its own never becomes a
track.

### Step 3. Bridge flickers, and allow longer gaps at burrows

- **Normal gaps:**
  - A track may skip **up to 10 missing frames** (a third of a second).
  - The match radius grows 2 px per missed frame, up to 30 px.
  - Missing positions are filled in by straight-line interpolation and marked `interp`, so they are never mistaken
    for real detections.
- **At a burrow:**
  - If a track's last position is within **25 px of a labeled burrow**, it may vanish for **up to 300 frames
    (10 s)** and resume within 25 px.
  - Burrow gaps are not filled in, because the crab is underground.
- **Flicker:** tracks with 15 or fewer real detections are labeled `flicker`.

### Step 4. Flag tracks that are probably not crabs

These are **flagged, not deleted**, for a person (or a VLM) to confirm.

| Flag | Rule | Count in pilot | Share of detections per frame |
|---|---|---|---|
| `motionless` | Lasts ≥ 10 s, and 95% of its positions stay within 4 px of its median position | 61 tracks | 12.9 |
| `weak` | Lasts ≥ 5 s, but fewer than 25% of its detections reach 0.2 | 54 tracks | 3.6 |

### Step 5. Flag females that are really males

Run the male models (`models/v008/male_r200`) on the same frames. Flag a female track as `male_overlap` if a male detection
lies within **21.5 px** of it in at least **half** of its real frames.

**Where 21.5 px comes from:**
- For every female detection, take the distance to the nearest male detection, and plot a histogram of those
  distances.
- There is a sharp cluster peaking at 9 px (the same crab, found by both models), then a clear dip at 21 px.
- See `checks/female_temporal_pilot_v002/male_female_distance_hist.png`.

Result: 245 tracks flagged, 6.8 detections per frame.

### Step 6. Review the flags, then remove what is confirmed

A person goes through the flagged tracks on picture sheets, marking each one as not a crab, male, or female. Then:
- remove tracks confirmed as not a crab or male;
- keep the rest.

How to do this is in `CHECKING.md`.

## What the pilot showed

**Continuity improved a lot.**

| | Old tracker | Pilot |
|---|---|---|
| Track pieces | 16,553 | 2,246 |
| Typical piece | median 2 frames | median 31 real detections |

- In the pilot, 84% of detections are in tracks lasting 10 s or longer, and 98% in tracks of 1 s or longer.
- The tracker filled in 30,733 positions (8.5 per frame) and joined 638 gaps at burrows.
- **Caveat:** longer tracks don't prove a track stays on the same crab. That has not been checked.

**Accuracy is not known yet.**
- No one has labeled the two answer-key frames, so there is no measured accuracy gain. This is the next step (see
  `CHECKING.md`).
- The scoring code has been tested, with placeholder labels.

**What we learned along the way:**
1. **Motionless does not mean "not a crab".**
   - Females can sit still at a burrow mouth for a long time. At least one flagged track (track 1333) looks like a
     real crab.
   - So step 4 must stay a review list, not an automatic filter.
2. **The first motionless rule caught too little.**
   - Requiring 30 s caught only 16 tracks.
   - A test for whether the image patch changes over time also caught nothing useful: the background mud changes
     about as much as a still crab does. It is now only recorded.
   - 10 s catches 61 tracks.
3. **The male claw didn't help sort males.**
   - Splitting male overlaps by whether the male model found a confident claw didn't separate them: many with no
     claw still looked like males.
   - Now there is one `male_overlap` group.
4. **Check burrow alignment by eye.**
   - An automatic fit said the burrow labels were off by (−7, −9) px, and a picture showed that shift was wrong.
   - The labels fit Cam 2_3 as they are.
5. **Weak tracks are a separate kind of junk.**
   - These are low-confidence tracks that move a little.
   - They needed their own group (`weak`).

## Next steps

1. **Label the two answer-key frames, and score each step** (`CHECKING.md`). This says which steps help, and which
   remove real females.
2. **Tune the numbers that matter most** against the answer key: continue threshold, gap lengths, motionless rules,
   male distance and male share.
3. **Check track identity:** on a few long tracks, look at the video and confirm the track stays on one crab,
   especially across gaps that were filled in or joined at a burrow.
4. **Scale up** to whole videos, and to Crab_Cam_2_2 once burrow alignment is checked there.
   - Re-run the male predictions with the 200-epoch model; the pilot used an older one.
5. **Longer term:** better female training labels.
   - Check VLM labels more carefully and retrain from scratch.
   - Possibly a female skeleton with more than one point.
