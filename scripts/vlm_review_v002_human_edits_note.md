# VLM review v002: deletions in human male frames (VLM-added instances only)

These rules come from reviewing the human male frames. They only remove instances the VLM added; human labels are never touched.

- **Delete by location, all 19 frames:** remove any VLM-added instance within 40 px of (2262, 1974). That spot is a water-filled pit whose striped reflection keeps being detected as a "male". It was confirmed in clip frames 200 and 1700.
- **Delete by ID:**
  - Pale blobs inside small round burrow holes, which look like water reflections. These are deleted per frame.
  - A recurring pale object in water at the left shore (f0 V152, f84 V158, f151 V158, f1359 V135, f1510 V133, f1661 V134). It stays in the same place in every frame, so it is treated as debris.
