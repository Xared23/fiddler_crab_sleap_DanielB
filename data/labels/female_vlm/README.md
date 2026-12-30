# VLM female labels (FBody only)

These are derived files. The human file `data/labels/Female_data/female_labels.v002.slp` is never modified.

- `female_labels.v002.vlm_revised_v001.slp`: the 16 human female frames. Every human FBody label is kept unchanged, and females the VLM confirmed from model candidates are added as user instances.
- `female_vlm_new_v001.slp`: 10 new frames from Crab_Cam_2_2 and Crab_Cam_2_3. Seeds come from female_v002 predictions (centroid threshold 0.05 and 0.01) and were reviewed by the VLM.

See `docs/vlm_labeling_progress.md` and `vlm_frames/review_v001/edits/` for how these were made.
