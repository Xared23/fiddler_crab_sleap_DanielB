# VLM-labeled male training frames (pilot v001)

Per-frame SLP files written with `vlm-import --as user` from
`vlm_frames/pilot_v001/labels/male_<video>_f<frame>.json`. Skeleton identical to
`danlabels.v007.slp` (Shell, Shoulder, Elbow, Claw, Arm). Seeded from the v007
frozen-best per-chunk predictions, corrected, plus newly found males.
Labels are by an AI vision model, not a human: review before trusting them.
See `docs/vlm_labeling_progress.md`. Human label files are untouched.
