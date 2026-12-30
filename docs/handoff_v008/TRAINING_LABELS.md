# How the v008 training labels were made

[Documentation index](../README.md) · [Hand-off models](README.md) ·
[VLM plan](VLM_PLAN.md) · [Checking](CHECKING.md)

Sources: the hand-off's [`README.md`](README.md) and the models'
`training_config.yaml`, plus what the collaborator told us on 2026-12-28. The
hand-off's own files stay unedited (they are pinned in `SHA256SUMS.repo`).

## Female labels (22 training frames, 1,841 crabs; 4 validation frames)

- The **first two frames** of the video were labelled **by hand**.
- Those same two frames were used to **start a vision-language model (VLM)**,
  which then labelled the remaining frames. The VLM was Claude, probably an Opus
  or Fable model.
- The model configs call the result "human + VLM v003 labels". The hand-off
  README adds that the VLM worked "starting from earlier model predictions".
- **The exact Claude model, the prompt and the code are not available**, so the
  labelling cannot be rerun or audited, only its output.
- The hand-off reports female accuracy on "the two held-out frames that were
  labeled entirely by a person". These are presumably the same two frames that
  started the VLM. The hand-off lists the validation frames as clip frames 481
  and 1252, Cam 2_2 frame 14400 and Cam 2_3 frame 20928; frame 20928 is
  VLM-labelled ([`CHECKING.md`](CHECKING.md)).

## Male labels (25 training frames, 3,611 crabs; 4 validation frames)

- Human labels, **revised and added to with a VLM** (hand-off README).
- Male accuracy is reported on two held-out frames labelled entirely by a
  person, which also helped choose the saved checkpoint.

## What follows

- **No independent measure of female accuracy exists.** The reported female
  F1 of 0.752 comes from the two frames that started the VLM and helped choose
  the checkpoint, so it is likely optimistic.
- **A Claude-based check is not independent of these labels.** The labelling
  model is unknown, so any Claude model could be it. This is the circularity
  [`VLM_PLAN.md`](VLM_PLAN.md) guards against: every VLM check must be scored
  against human labels that no VLM has touched.
- **The independent checks are human labels still to be made:**
  - the 400 blind track strips in `checks/female_blind_labels_v001/`;
  - the two answer-key frames (Cam 2_3 frames 20928 and 21600) in
    [`CHECKING.md`](CHECKING.md).
- **Not affected:** the female tracks themselves. `pilot.py` uses no VLM, and
  its output was reproduced exactly from the models and code
  ([`PILOT_REPRODUCTION.md`](PILOT_REPRODUCTION.md)).
- The labels themselves (`train.slp`, `val.slp`) are not in this repository.
  The hand-off lists them as available on request.
