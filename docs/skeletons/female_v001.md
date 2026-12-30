# Female skeleton `female_v001` (VLM-proposed, pilot stage)

Status: **design for the pilot**; not yet reviewed by the user. Project-relative
paths. Written 2026-11-25 before any female labeling with it.

## What is resolvable at this resolution (evidence)

Both cameras are 7680x4320, top-down. A female's pale dorsal carapace is only
about **18–30 px wide and 10–20 px long**; walking legs add a dark fringe out to
~40 px. The two female chelae are small (a few px) and usually indistinguishable
from the legs and mud texture. Example crops viewed while designing (all from
`vlm_frames/pilot_v001/design/`, upscaled 4x, grid labels in video px):

- `clip_cam2_8k_f000350_crop3049-1053-100-100_up4_grid25.jpg` — clear carapace, legs both sides
- `clip_cam2_8k_f000350_crop3129-956-100-100_up4_grid25.jpg` — carapace + possible raised pale chela ~30 px away
- `clip_cam2_8k_f000350_crop3483-1067-100-100_up4_grid25.jpg` — carapace, tiny pale spot at one corner (chela?)
- `clip_cam2_8k_f000350_crop3302-1149-100-100_up4_grid25.jpg` — cluttered; FBody barely interpretable
- `Crab_Cam_2_2_f000000_crop3880-1020-120-100_up4_grid20.jpg`, `..._crop3960-1380-...` — typical walking females

Conclusion: carapace centre and the carapace's long (left–right) axis are
reliable; heading (front vs back) is only sometimes decidable; claw tips are
rarely visible. Per the "fewer reliable nodes" rule the design has a reliable
core plus optional nodes that are left null unless clearly seen.

## Nodes

| Node | Definition | Expected availability |
|---|---|---|
| `FBody` | Centre of the dorsal carapace — **same definition as the human labels in `female_labels.v002.slp`** (centre of the pale carapace patch, not of the leg span). | always when the crab is visible |
| `FFront` | Midpoint of the anterior (frontal) carapace margin, between the eyestalk bases. | only when heading is decidable |
| `FLShoulder` | Crab's **left** anterolateral carapace corner (where the left cheliped and first legs attach; lateral end of the carapace's long axis). | only when heading is decidable |
| `FRShoulder` | Crab's **right** anterolateral corner. | only when heading is decidable |
| `FLClaw` | Tip of the crab's left (small) chela. | rarely; null unless clearly seen |
| `FRClaw` | Tip of the crab's right (small) chela. | rarely; null unless clearly seen |

Both claws are small and roughly symmetric, so the layout is mirror-symmetric:
there is no male-style Shoulder→Elbow→Claw chain on one side.

Edges: `FBody–FFront`, `FBody–FLShoulder`, `FBody–FRShoulder`,
`FLShoulder–FLClaw`, `FRShoulder–FRClaw`.

Symmetries: `[FLShoulder, FRShoulder]`, `[FLClaw, FRClaw]` (so SLEAP's
horizontal-flip augmentation swaps them correctly).

## Deciding the crab's left/right

The crab's own left/right, as seen from above (dorsal view). With the crab's
front pointing image-up, its left is image-left. Front is the side carrying the
eyestalks/chelae and the straight frontal margin; walking legs fan out to the
sides and slightly backward; the carapace is wider than long, so the front is on
one of the two long edges. Heading evidence used, in order: visible chelae or
eyestalks; leg fan direction (legs sweep backward); burrow/motion context only as
a tiebreaker, never alone.

## When a node is null

- `FBody` null only if no carapace is visible (then the crab is not labeled).
- If heading is not decidable with reasonable confidence: `FFront`,
  `FLShoulder`, `FRShoulder`, `FLClaw`, `FRClaw` are all null (we never guess
  left/right — a random L/R would teach the model contradictory targets).
- A claw is null unless its tip is visibly separate from legs/mud.
- Crabs partly in a burrow: label what is visible; FBody at the visible carapace centre.

## Pilot finding (2026-11-25): heading is rarely decidable

4x close-ups of predicted females in Crab_Cam_2_3 frame 192
(`vlm_frames/pilot_v001/f_c23_f000192/zoom/*.jpg`, e.g. FBody seeds near
(3982,1844), (4026,1850), (3979,1920), (3042,1494)) show a pale carapace and dark
legs, but in most cases neither eyestalks nor chelae separate from the leg fringe,
so front/back, and therefore crab-left/right, can't be decided. A pale oval can also
be confused with a male's claw at this scale. **No female frame has been labeled
with this skeleton.** Before labeling, the user should choose between: (A) FBody only
(focus effort on complete FBody recall), (B) FBody plus an optional FFront, or (C) the
full design above with mostly-null nodes.

## Open ambiguities / risks (for the user to decide)

1. Missing-node targets: SLEAP trains a null node as an empty confidence map,
   i.e. "not present here". If heading is undecidable for most females, the
   optional nodes will be mostly null and the model may learn to suppress them.
   The pilot reports the fraction of females with decidable heading so the user
   can choose between keeping these nodes or reducing to FBody + fewer nodes.
2. Human FBody frames (16) have no other nodes. Use them for the centroid model
   (FBody-anchored) as-is; for the centered-instance model, either include them
   (optional nodes then train as absent) or exclude them / add VLM nodes to them
   in a separate derived file (human FBody never modified).
3. Claw tips may prove unlabelable in practice; if <10% of females get them in
   the pilot, recommend dropping `FLClaw`/`FRClaw`.
