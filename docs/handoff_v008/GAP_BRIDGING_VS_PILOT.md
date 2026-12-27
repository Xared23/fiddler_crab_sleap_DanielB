# Gap bridging (this repository) and the female temporal pilot (hand-off)

[Documentation index](../README.md) · [Gap bridging](../GAP_BRIDGING.md) ·
[Hand-off plan](PLAN.md) · [Integration](INTEGRATION.md)

Both pieces of work fix the same symptom: detector misses that cut one crab's
track into many short pieces. They do it at different layers, on different
animals and models. They agree on most of the evidence and differ in a few
design choices. This note compares them and recommends how to combine them.
All numbers are from the two projects' own outputs:
- `checks/female_temporal_pilot_v002/`, recomputed on 2026-12-23;
- `docs/GAP_BRIDGING.md`;
- `predictions/test_runs/grace_261015_2124_15646126/`.

## What each one is

| | `scripts/gap_bridging/` (this repo, v001–v007) | `pilot.py` (hand-off, v002) |
|---|---|---|
| Animals, model | Males, v007 (5 nodes: Shell…Arm) | Females, v008 (1 node: FBody); v008 males only as a reference |
| Data so far | Cam 2_2, frames 14250–14549 (300) and 13410–15409 (2,000) | Cam 2_3, frames 20400–23999 (3,600) |
| Layer | **Post-processor.** Links finished body-first tracklets, END → START | **Replacement tracker.** Links raw detections frame by frame |
| Input | `observations.parquet`: accepted rows with `tracklet_id`, plus rows the tracker rejected (with `rejection_reason`) | Raw centroid detections at peak threshold 0.05 |
| Linking | Per-gap candidate pairs; sqrt(dt) gate fitted to data; velocity prediction; heading, size and claw-side cues; learned scorer S1 (p ≥ 0.5, default since v007); Hungarian assignment with a chain-aware margin veto | Online Hungarian on distance only; radius 12 px + 2 px per missed frame, capped at 30; no motion model; near-ties counted (`contested`) but never vetoed |
| Low-score detections | Adopted inside a gap (**recovered**, ≤ 8 px from the path) or at either end (**tail**, ≤ 15 frames) | Two thresholds: a track **starts** only at ≥ 0.20 and **continues** at ≥ 0.05 |
| Longest gap | `max_gap` 30 frames (1 s), chosen on planted hold-outs | 10 frames anywhere; **300 frames (10 s) within 25 px of a labelled burrow** |
| Fill | Cubic Hermite path with rigid limbs; damped beyond the prediction horizon | Straight line (`interp`); burrow gaps left empty |
| Junk handling | `spurious` flag: 1 real frame and median score < 0.6 | Flags `flicker`, `motionless`, `weak`, `male_overlap`, for review; nothing deleted |
| Validation | Planted gaps (hold-out precision and recall, decoys, flicker plants) over 5 seeds, plus by-eye link audits; no identity ground truth | Synthetic tracker tests; hand answer key built but **not yet labelled**; no identity check |

## Where they agree

1. **Most fragmentation is the detector, not motion.**
   - Gap bridging's by-eye audit of 20 long bridges (gaps 10–40) found the crab
     "visible and stationary throughout the gap in every row, often at a burrow
     mouth" (GAP_BRIDGING.md, horizon sweep).
   - The pilot's burrow rule turns that observation into a mechanism. Its
     finding that motionless tracks include real females (track 1333) is the
     same phenomenon seen from the other side.
2. **Low-score detections are worth keeping, but only next to a confident
   track.** This idea now exists three times:
   - gap bridging's recovery and tail adoption of rejected rows;
   - the repository's own v007 grace tests (birth ≥ 0.2, continuation ≥ 0.05,
     5-frame grace; `docs/prediction_grace_tests.md`);
   - the pilot's start/continue thresholds.

   The results line up. On Cam 2_2 males (1,000 frames), the grace test cut
   track IDs from 3,528 to 1,239 and raised the median observations per ID
   from 2 to 9. On Cam 2_3 females, the pilot keeps every ≥ 0.2 detection
   (109.9 per frame) and adds 27.9 weak continuations per frame.
3. **Flag, don't delete.** Both keep every row and leave rejection to a
   consumer or a reviewer (`trajectory_status`; the review sheets).
4. **Neither has validated identity.** Longer tracks are not shown to stay on
   one crab in either project.

## Where they pull against each other

1. **Long gaps at burrows.**
   - Gap bridging deliberately stops at 30 frames. Its literature note (Brodie
     et al.: burrow retreats last a median of 2.7 min) concludes that losses of
     more than 1–2 s "are a different regime that interpolation should not reach
     into". Its precision-1.0 rule already fails between 10 and 30 frames on
     2,000 frames (D-016).
   - The pilot re-links up to 300 frames at a burrow, with no fill. It never
     interpolates into the gap, so it respects the first point. But re-linking
     whoever appears within 25 px of a burrow in the next 10 s is an identity
     claim that nothing has tested: burrows are shared, and males visit them.
   - In the pilot window, 178 of 2,246 tracks contain at least one burrow join
     (638 joins).
   - **Implication:** report burrow joins as a separate link class, and keep it
     out of any identity statistic until direction 3 (identity check) has
     looked at them.
2. **Gate and cost.**
   - Gap bridging measured how far males move across losses: over 30 frames,
     a median of 1.4 px and a 99th percentile of 20 px. It therefore replaced
     a linear radius with a sqrt one, `r(dt) = max(6, 1.25 · 3.73 · √dt)` px
     (v002). That is 6 px at dt = 1 and 15.5 px at dt = 11.
   - The pilot allows 12 px and 30 px at the same two gaps: about twice the
     male radius at the long end. It also has no margin veto, which gap
     bridging found necessary against swaps.
   - **Measured on females (2026-12, `checks/female_gap_link_v001`), twice
     the male radius is not too wide for females.** Females move further
     than males, and by how much depends on the camera.
     - The 99th percentile of female displacement over 30 frames is 23.5 px
       on Cam 2_2 and 38.2 px on Cam 2_3, against 20 px for males.
     - Fitted to unflagged female runs, the sqrt gate has k = 4.56 (Cam 2_2)
       and 7.50 (Cam 2_3), against 3.73 for males.

     | dt (frames) | Male gate | Female fit, Cam 2_2 | Female fit, Cam 2_3 | Pilot |
     |---:|---:|---:|---:|---:|
     | 1 | 6.0 | 6.0 | 9.4 | 12 |
     | 11 | 15.5 | 18.9 | 31.1 | 30 |
     | 30 | 25.5 | 31.2 | 51.4 | 30 (cap) |

     - At long gaps, the pilot's radius is about right for Cam 2_3 and
       somewhat wide for Cam 2_2. At dt = 1 it is wider than both female fits.
     - The male gate is too narrow for females. On planted 11–30-frame gaps
       cut where the crab moved most, the male gate's recall is 0.914 and
       0.824. The pilot's linear radius gets 0.963 and 0.894, and the
       per-video female fit gets 0.947 and 0.966. Precision is ≥ 0.995 for
       every gate.
     - So the sqrt form transfers, but the male constant does not. A gate
       for females has to be fitted on female tracks from the same video.
   - The hold-out covers only the 11–30-frame extension
     (`scripts/female_gap_link.py`). The pilot's own links at ≤ 10 frames
     were not re-tested.
   - The pilot's contested-link count is low (13 links in 9 tracks in its
     window). The extension's margin veto refused 0 joins on Cam 2_2 and 4
     on Cam 2_3, so near-ties are rare at these gaps.
3. **The skeleton features do not transfer, but the scorer runs without them.**
   - Every gap-bridging feature beyond position comes from the 5-node male
     skeleton: heading, body-frame offsets, carapace size and claw side. The
     learned scorer was trained only on Cam 2_2 frames 13410–15409 of v007.
   - With one female node, only the position, velocity, length and rival
     terms survive.
   - **Tested 2026-12 (`checks/female_gap_bridging_v001`).**
     - `bridge_gaps.py` runs unchanged on female pilot tracklets. The
       male-trained S1 (v007 default, p ≥ 0.5) had the best recall on
       15–30-frame hidden gaps: 0.99 on both cameras, against 0.89–0.96 for
       the hand cost.
     - It made at most 1 wrong join per camera in the test-fold plants of
       that length.
     - A scorer retrained on female hidden gaps did no better.
     - The earlier advice not to reuse the v007 scorer for females is
       withdrawn for linking, but with a limit. The hold-out has no decoys
       on females, because decoys need claw-side or size cues, so a track
       whose true continuation is missing is not tested.
4. **Male inputs change under it.**
   - Gap bridging is validated on v007 male predictions. The hand-off's v008
     male model (200 epochs) is about equal on F1 (0.913 vs 0.919, on 2 frames).
   - The learned scorer would still need the v007 scaling check
     (`jobs/gap_scaling_v007_submit.sh`) before it is trusted on v008 output,
     or on Cam 2_3 at all (GAP_BRIDGING.md, "Not re-validated").
5. **How progress is reported.**
   - The pilot's headline (16,553 → 2,246 pieces; median 2 → 31 frames)
     counts pieces. Counting detections instead, the old tracker already put
     83% of detections in tracklets of ≥ 30 frames and 56% in tracklets of
     ≥ 300 frames. The pilot's figures are 98% and 84% (`SUMMARY.json`).
   - The gain is real, but most of the 16,553 pieces are tiny fragments that
     hold few detections.
   - Gap bridging reports detection-weighted and hold-out measures; future
     pilot reports should do the same.

## How to combine them

- **Males:** keep the repository path: body-first tracklets, then
  `bridge_gaps.py` with the v007 default. To use the hand-off's v008 male
  model, predict, track, re-run the v007 scaling check on Cam 2_3, and only
  then trust the learned scorer.
- **Females:** keep the pilot's tracker as the base. It works on the raw
  0.05 detections that a female pipeline needs. Then borrow three things from
  gap bridging, in this order:
  1. **The planted hold-out** (`gap_bridging/holdout.py` idea): delete runs of
     frames from long, confident female tracks and score whether the tracker
     re-links them. This measures link precision and recall without the
     answer key, which makes direction 2 (tuning gap lengths and radii)
     possible before anyone labels.
  2. **The sqrt gate and a margin veto**, tested on that hold-out against the
     pilot's linear radius.
     - Steps 1 and 2 are done for 11–30-frame gaps
       (`checks/female_gap_link_v001`).
     - The female gate must be refitted for each video. The male constant
       loses recall (see "Gate and cost" above).
  3. **Bridged male trajectories for `male_overlap`.** Male flicker currently
     lowers a female track's male-overlap fraction frame by frame.
- **Burrow joins:** treat them as their own link class in both tools. If
  identity checks support them, gap bridging could gain the same
  burrow-aware long-gap class. If they don't, the pilot should drop it.
- **Answer key:** this stays the only check on what the steps do to female
  precision and recall. The hold-out above measures linking, not detection.
