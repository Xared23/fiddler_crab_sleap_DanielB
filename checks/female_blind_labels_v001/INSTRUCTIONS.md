# Labelling the blind female sample

Each image in `items/` is one tracked object from a fiddler-crab video. Please
label it in `labels.csv`, one row per image. The plan behind it is in
`docs/handoff_v008/VLM_PLAN.md`.

**Keep it blind.**
- Do not open `_key/`, the pilot folders or any review sheets until you have
  finished labelling.
- If two people label, each works in a separate copy, for example
  `labels_AB.csv` and `labels_CD.csv`, without discussing items.

## What an image shows

- **Top left, `context`:** a wide view (512 px of the frame) at the middle of
  the track. The small box marks the area of the close-ups.
- **The other tiles:** close-ups (128 px, shown at 2x), centred on the tracked
  object, in time order.
  - `before`: 15 frames (0.5 s) before the track starts.
  - `t=+X.Xs`: up to 8 moments when the object was detected, in seconds from
    its first detection.
  - `after`: 15 frames after the track ends.
- The four yellow ticks mark the tracked position. The object is between them.
  The ticks do not cover it.
- The header gives the track's duration.

## Columns to fill

| Column | Values | Meaning |
|---|---|---|
| `is_crab` | `crab`, `not_crab`, `unsure` | Is the marked object a crab in most tiles? Mud, shell, burrow rim, shadow or debris → `not_crab`. |
| `sex` | `female`, `male`, `unsure` (blank if not a crab) | Males have one very large claw. |
| `one_animal` | `yes`, `no`, `unsure` (blank if not a crab) | Does the mark stay on the same crab in every detected tile? `no` if it moves onto a different crab or onto background. |
| `notes` | free text | Anything odd, such as "crab enters burrow at t=+4 s". |
| `labeller` | your initials | |

Leave `item_id` and `image` as they are. Use `unsure` freely: a confident wrong
label is worse than `unsure`.
