# Defect log

## D-001 — staged linking lets a margin-vetoed endpoint link at a later stage
- **Found:** 2026-10-30, final review of long-gap bridging (I-1)
- **Status:** fixed
- **Where:** scripts/gap_bridging/candidates.py:604-621 (`link_tracklets`)
- **Symptom:** an END/START whose stage-k pair was `refused_margin` stays free; at stage k+1 its runner-up only sees stage-(k+1) candidates, so it links to a farther long-gap candidate with "no competitor"
- **Repro:** A ends f10; B, B2 start f12 at (0, ±1.5); C starts f20 at (3, 0); sqrt, max_gap 15 → A→C linked at stage 2
- **Impact:** sqrt runs at max_gap > 5 can contain links the margin veto should have refused (none on the demo)
- **Regression test:** tests/test_gap_bridging_candidates.py::StagedLinkingTests::test_regression_D001_vetoed_endpoint_not_relinked
- **Fix:** vetoed END/START removed from later stages (`vetoed_end`/`vetoed_start` in `link_tracklets`); later gate-passing pairs are `refused_assignment` "endpoint vetoed at stage s" (fix wave, uncommitted)

## D-002 — `gate_model: linear` no longer reproduces v001 interpolated paths
- **Found:** 2026-10-30, final review (I-2)
- **Status:** fixed
- **Where:** scripts/gap_bridging/geometry.py:419-420 (`fill_bridge`)
- **Symptom:** tangent damping for dt > prediction_horizon_frames is applied under both gate models; linear demo fills differ from v001 by up to 1.23 px (max_gap 5) and 27.8 px (max_gap 30)
- **Repro:** `fill_bridge(a, b, ..., BridgeConfig(gate_model='linear'))` with dt = 60 and non-chord endpoint velocities differs from the undamped Hermite
- **Impact:** linear-model outputs since 91b5d6c have different interpolated coordinates from v001
- **Regression test:** tests/test_gap_bridging_geometry.py::DampedFillTests::test_regression_D002_linear_fill_not_damped; tests/test_gap_bridging_pipeline.py::LinearGoldenTests
- **Fix:** `fill_bridge` damps only when `cfg.gate_model == "sqrt"`; linear outputs equal 3233ca6 on the demo at max_gap 5 and 30 (fix wave, uncommitted)

## D-003 — no golden test pins the linear model to v001 on the demo
- **Found:** 2026-10-30, final review (I-3)
- **Status:** fixed
- **Where:** tests/test_gap_bridging_pipeline.py
- **Symptom:** D-002 was not caught by any test
- **Repro:** n/a (missing test)
- **Impact:** legacy reproducibility unprotected
- **Regression test:** tests/test_gap_bridging_pipeline.py::LinearGoldenTests::test_regression_D003_linear_demo_golden
- **Fix:** golden test pins counts, interpolated-row sha256 d459e647… and audit-table sha256 882625ca… (fix wave, uncommitted)

## D-004 — candidate enumeration is O(time-window pairs) Python objects
- **Found:** 2026-10-30, final review (I-4)
- **Status:** fixed
- **Where:** scripts/gap_bridging/candidates.py:85-117 (`_enumerate_pairs`), :623-628
- **Symptom:** every (END, START) pair within max_gap frames gets a LinkDecision and a links row although ~99 % fail the displacement gate; ~570 B per pair, ≈ 30 GB at max_gap 60 on the full dataset
- **Repro:** demo, sqrt, max_gap 60: 201,887 decision rows, 198,570 refused_gate
- **Impact:** memory and audit volume of the full-dataset sweep
- **Regression test:** tests/test_gap_bridging_candidates.py::RadiusPrefilterTests
- **Fix:** sqrt prefilter `_prune_radius` + per-START-frame vectorised `_enumerate_pairs`; pruned pairs counted in `link_tracklets(stats=)` and marker `counts.candidate_pairs`; linear unpruned (fix wave, uncommitted)

## D-005 — `--margin` is a silent no-op under the sqrt gate model
- **Found:** 2026-10-30, final review (I-5)
- **Status:** fixed
- **Where:** scripts/bridge_gaps.py:306-307, :360
- **Symptom:** `--margin` sets `minimum_cost_margin`, which the sqrt model ignores
- **Repro:** `bridge_gaps.py --config gap_bridging_v001.yaml --margin 0.5 ...` → marker gate margin 0.25
- **Impact:** margin scans under sqrt silently return the default
- **Regression test:** tests/test_gap_bridging_pipeline.py::CliTests::test_regression_D005_margin_sets_active_model
- **Fix:** `with_margin` in scripts/bridge_gaps.py routes `--margin` to the active model's field (fix wave, uncommitted)

## D-006 — YAML comment says the sqrt cost divides by r(dt)
- **Found:** 2026-10-30, final review (M-6)
- **Status:** fixed
- **Where:** configs/tracking/gap_bridging_v001.yaml:18
- **Symptom:** comment says `dist / r(dt)`; code divides by the extended radius R
- **Repro:** read the comment
- **Impact:** documentation only
- **Regression test:** n/a (comment)
- **Fix:** comment now says the cost divides by the extended radius R (fix wave, uncommitted)

## D-007 — hold-out never plants a gap longer than the horizon, so the default rests on a blind spot
- **Found:** 2026-10-31, final review of gap bridging v003 (C1, I3)
- **Status:** fixed
- **Where:** scripts/bridge_gaps.py `sweep` (`gaps = [g for g in holdout_gaps if 1 <= g <= horizon]`); pooling and rule only in an untracked /tmp script
- **Symptom:** at horizon H no crab is absent longer than H, so a long absence linked to a neighbour within H is never scored; the shipped default 45 passed the rule although the sweep's only false link (seed 0, planted gap 60, linked at gap 38 in stage 4) is within reach of 45
- **Repro:** `run_holdout` at max_gap 45, seed 0, gaps 1..60, `--per-gap 8 --decoys 4 --flicker 2` → plant t000042944 linked to t000043141 at gap 38, cost 0.86
- **Impact:** default horizon chosen on unscored cases (45 instead of 30); the derivation was not reproducible from the repository
- **Regression test:** tests/test_gap_bridging_holdout.py::RuleTests::test_false_link_at_38_under_45_fails_45_and_30_passes, ::RuleTests::test_capped_sweep_is_refused, ::RuleTests::test_false_link_from_a_plant_beyond_the_horizon, ::PoolTests; tests/test_gap_bridging_sweep.py::SweepTests::test_holdout_by_gap, ::SweepTests::test_pool_cli
- **Fix:** the sweep plants every gap at every horizon (a plant beyond the horizon is a miss unless linked, and its links are false links); `holdout.pool_sweeps` / `holdout.apply_rule` and `bridge_gaps.py pool` pool seeds and apply the rule (refusing horizons scored on different gaps); default `max_gap` 45 → 30 in `BridgeConfig` and the YAML (fix wave, uncommitted)

## D-008 — claw-side veto fires on Shoulder flips of one crab
- **Found:** 2026-10-31, final review of gap bridging v003 (I1)
- **Status:** fixed (guarded)
- **Where:** scripts/gap_bridging/candidates.py `_cue_terms`
- **Symptom:** the side sign `sign(u × w)` flips when the Shoulder keypoint jumps to the other end of the body axis; all 18 demo vetoes at max_gap 45 had antiparallel Shell→Shoulder and parallel Shell→Claw vectors, and one vetoed pair (41951→42378) is chained into one trajectory through a one-frame tracklet
- **Repro:** demo, default config, max_gap 45 → 18 `refused_gate claw_side` rows before the fix
- **Impact:** fragmentation (true links refused) wherever a fragment carries a flipped Shoulder; no link changed on the demo
- **Regression test:** tests/test_gap_bridging_cues.py::AxisFlipTests (test_axis_reversed_claw_aligned_is_not_vetoed, test_genuine_opposite_claw_is_vetoed, test_true_turn_keeps_the_ordinary_rule, test_unknown_vectors_never_flip, test_suppression_iff_axis_reversed_and_claw_kept), ::DemoCueTests::test_cues_change_few_sqrt_decisions
- **Fix:** `_axis_flip` (`u_a·u_b < 0` and `c_a·c_b > 0`) sets the side term to 0 and lifts the veto; such pairs that would have been vetoed get `; axis_flip` in their reason and are counted in marker `counts.claw_side_suppressed` (demo 45: 18 → 0 vetoes, 18 suppressed, link set unchanged). The rule also lifts the veto for different-handed crabs facing opposite ways (hold-out decoys), see docs/GAP_BRIDGING.md (fix wave, uncommitted)

## D-009 — hold-out positives are long-tracklet halves, so a scorer trained on them under-scores natural breaks
- **Found:** 2026-11-01, gap bridging v004 integration
- **Status:** mitigated in v005 (`sweep --profile short` plants halves matching the natural length mix; the retrained scorer gives p >= 0.5 to 97-98% of natural links in every length bin; the learned model stays an option because the threshold recipe, not the confound, now limits demo links; see docs/GAP_BRIDGING.md v005)
- **Where:** scripts/gap_bridging/holdout.py `plant_gaps` (`min_tracklet_len` 40, `margin` 3); scripts/gap_bridging/train.py
- **Symptom:** every planted positive has both halves ≥ 4 frames (seed 0, horizon 30: min 4, median 42), whereas 75% of the demo's 827 natural links have a 1-frame side. The first trained scorer (pre fold-correction, threshold 0.98) gave `p >= 0.98` to 3% of natural 1-frame links and 86% of ≥ 20-frame links; the committed fold-corrected scorer (threshold 0.9944) keeps 26 of the demo's 827 links at horizon 30 and 704 at `p >= 0.5`, while its hold-out recall over all plants is 0.33 (trained threshold) to 0.97 (`p >= 0.5`, horizon 60)
- **Repro:** `pipeline.pair_feature_export` on the demo + `scorer.load_scorer('configs/tracking/link_scorer_v001.joblib').predict_proba`, grouped by `min(n_frames_a, n_frames_b)`
- **Impact:** the frame-deletion hold-out cannot validate a learned scorer on the breaks that matter (short natural fragments); the promotion rule is blind to the demo loss (801 links at the trained threshold, 123 at `p >= 0.5`)
- **Regression test:** n/a (data property); the comparison tables in docs/gap_bridging_v004_comparison*.md and the demo link counts in docs/GAP_BRIDGING.md document it
- **Fix (proposed):** plant gaps that leave short halves (1 to 3 frames) or drop the tracklet-length features (`n_frames_*`, `size_n_*`, `claw_side_n_*`, `vel_known_*`) and retrain; judge any learned variant on demo link counts as well as the hold-out

## D-010 — isotonic calibration puts the precision-1.0 threshold at p = 1
- **Found:** 2026-11-01, gap bridging v004 training
- **Status:** fixed (sigmoid is the default; a threshold ≥ 1 or an unreachable target is refused unless `--allow-degenerate-threshold`)
- **Where:** scripts/gap_bridging/train.py `fit_scorer`, `choose_threshold`
- **Symptom:** with isotonic calibration the top plateau of the OOF probabilities is exactly 1.0, so the smallest threshold with OOF precision 1.0 is 1.0; every accepted pair then has cost `-log 1 = 0`, the assignment cannot rank accepted candidates and `learned_margin` has nothing to measure
- **Repro:** `bridge_gaps.py train --sweeps logs/gap_sweep_v004/current/seed_0..4 --out /tmp/x.joblib` → manifest `threshold 1.0`
- **Impact:** degenerate costs under the learned model
- **Regression test:** tests/test_gap_bridging_train.py (degenerate and unreachable thresholds refused and allowed; isotonic on separable data raises)
- **Fix:** sigmoid (Platt) calibration keeps the ranking (threshold 0.9805 on the pre-correction labels, 0.9944 on the corrected ones) and `train_command` refuses degenerate or unreachable thresholds

## D-011 — single global assignment loses short links that staging keeps; a stronger gap penalty does not recover them
- **Found:** 2026-11-01, gap bridging v004 comparison
- **Status:** documented (`assignment: staged` stays the default)
- **Where:** scripts/gap_bridging/candidates.py `_stages`, `_assign`
- **Symptom:** demo at max_gap 30: staged 827 links, global 781 (fixed dummy), 772 (adaptive dummy); 59 staged links (36 of them 1 to 2 frame gaps) become `refused_assignment` because a cheaper long-gap pair claims an endpoint, while only 4 new links appear. Raising `gap_penalty` from 0.06 to 0.12/0.2/0.3/0.5 under global gives 783/765/722/665 links: the penalty pushes long pairs over `max_cost` faster than it reorders contested components. On the planted hold-out global and staged are identical at every gap, horizon and fold
- **Repro:** `bridge_gaps.py run --config configs/tracking/gap_bridging_v004_global.yaml` vs defaults on the demo
- **Impact:** the hold-out cannot adjudicate the 55 demo links (both variants score alike); staging remains the better-supported choice on this clip
- **Regression test:** tests/test_gap_bridging_assignment.py (global equals staged with a single stage; adaptive dummy properties); tests/test_gap_bridging_pipeline.py::FeatureExportTests::test_global_adaptive_variant_runs_with_invariants
- **Fix:** none needed for the default; a joint formulation that prices chain consistency (min-cost flow over tracklets, next-steps item 5) is the principled alternative

## D-012 — compare selected the full TRUTH_SCHEMA from older truth tables
- **Found:** 2026-11-01, planning gap bridging v005
- **Status:** fixed
- **Where:** scripts/gap_bridging/compare.py `fold_scores` (`.select(holdout.TRUTH_SCHEMA.names)`)
- **Symptom:** any new truth column would have made `fold_scores` raise on every hold-out written before the column existed (including `logs/gap_sweep`, which `RealSweepTests` reads)
- **Repro:** add a column to TRUTH_SCHEMA and run tests/test_gap_bridging_compare.py::RealSweepTests
- **Impact:** v004 sweeps could not have been compared by v005 code
- **Regression test:** tests/test_gap_bridging_compare.py::TruthSchemaToleranceTests
- **Fix:** select the intersection of the schema's names and the table's columns

## D-013 — pair-level threshold rule charges the scorer for negatives the assignment removes
- **Found:** 2026-11-02, assessing the v005 threshold recipe
- **Status:** mitigated in v006 (`train --threshold-rule pipeline`); the pair-level rule stays the default
- **Where:** scripts/gap_bridging/train.py `choose_threshold` (smallest OOF probability with pair precision at the target); scripts/gap_bridging/config.py `learned_unmatched_probability` (fixed 0.5 dummy)
- **Symptom:** re-scoring the v005 short-profile hold-outs with S1, pair precision is flat near 0.97 from p = 0.5 down to 0.2 (train fold: 10 of 402 negatives above 0.5, 13 above 0.2, 19 above 0.1), so the rule lands at 0.989 and keeps 35% of the demo's 827 natural links, while the full linker at p >= 0.5 makes one false link in 600 plants: the one-to-one assignment and margin veto remove almost every negative the pair count charges to the scorer. Independently, the dummy diagonal −log(0.5) rejects every pair with p < 0.5 whatever `learned_min_probability` says, so thresholds below 0.5 were inert
- **Repro:** `bridge_gaps.py train --sweeps logs/gap_sweep_v005/current_short/seed_{0..4}` (pair rule) vs `... --threshold-rule pipeline`; compare `threshold` and `pair_threshold` in the manifest and the demo link counts of the two overlays
- **Impact:** v004/v005 learned scorers were judged at thresholds the pipeline never needed; S1 lost 11 demo links and one gap-2 plant (p = 0.49) for no precision gain
- **Regression test:** tests/test_gap_bridging_threshold.py (choice rule, train-fold-only curve, dummy tied to the threshold), tests/test_gap_bridging_sweep.py::TrainCompareCliTests::test_train_pipeline_threshold_rule_end_to_end, tests/test_gap_bridging_train.py::TrainCommandTests::test_pair_oof_rule_unchanged_by_v006
- **Fix:** v006 `gap_bridging.threshold`: the threshold is chosen after assignment on train-fold plants of the horizon-30 hold-outs, cross-fitted (each plant linked by the CV fold model that never saw its pairs; the first draft scored them in-sample and would have promoted S2 at 0.103, the cross-fitted choice is 0.478), with `learned_unmatched_probability` tied to it in the written overlay

## D-014 — the 2000-frame demo's template test checks the abandoned re-encode profile
- **Found:** 2026-11-05, copying the 2,000-frame demo from `my-code` (8edb144) onto `sam`
- **Status:** wontfix on `sam` (test skipped with its reason); the source lives on `my-code`
- **Where:** tests/test_crab_demo_2000.py `test_template_matches_profile`; docs/demo/README_2000.template.md; scripts/prepare_crab_demo.py `configure_demo_2000`
- **Symptom:** the test asserts the template names `Crab_Cam_2_2.frames_013400_015399`, `13400`, `15399` and `10-Mbit/s` (the superseded H.264 re-encode profile set by `configure_demo_2000`), but the template was rewritten for the lossless-chunk workflow that starts at keyframe 13410, so the test fails on `my-code` as committed. The module also imported `prepare_crab_demo` without putting `scripts/` on `sys.path`, so it failed to import when run alone
- **Repro:** `pytest tests/test_crab_demo.py tests/test_crab_demo_2000.py -k template` at 8edb144 → `AssertionError: 'Crab_Cam_2_2.frames_013400_015399' not found in ...`
- **Impact:** none on data: the bundle's receipt and all 55 payload hashes verify; the stale test only guards the abandoned profile
- **Regression test:** none (a stale test of dead code; the skip states why)
- **Fix:** on `sam`, `@unittest.skip` with the reason and a `sys.path` insert (fad9f87); on `my-code`, either delete the test with `configure_demo_2000` or point it at the chunk template

## D-015 — gap_scaling `_seed_dirs` picked up the sweep log files
- **Found:** 2026-11-05, first finalize run of the v007 scaling study (job 16912503)
- **Status:** fixed
- **Where:** scripts/gap_scaling.py `_seed_dirs`
- **Symptom:** `natural` failed with `NotADirectoryError: .../w300/current/seed_0.log/sweep_summary.csv`: the glob `seed_*` matches the `seed_<k>.log` files the Slurm job writes beside each seed folder
- **Repro:** a variant folder holding `seed_0/` and `seed_0.log` → `_seed_dirs` returned both
- **Impact:** the finalize job stopped after compare; no wrong numbers were written
- **Regression test:** tests/test_gap_scaling.py::test_regression_D015_seed_dirs_skip_logs
- **Fix:** keep only directories whose suffix after `seed_` is an integer

## D-016 — the precision-1.0 promotion rule cannot be met on larger data
- **Found:** 2026-11-05, v007 scaling study (`docs/gap_bridging_v007_scaling.md`)
- **Status:** wontfix as a rule; superseded for the default by user decision (2026-11-08): the learned S1 at p >= 0.5 retrained on the 2,000-frame demo was promoted to the default without passing it
- **Where:** promotion rule (docs/GAP_BRIDGING.md, v005/v006 "Promotion decision"); scripts/gap_bridging/compare.py `promotion_check`, `compare_variants` (checks at the baseline's chosen horizon)
- **Symptom:** the rule asks for test-fold precision exactly 1.0 at every planted gap through 30. On nested windows of 600, 1000 and 2000 frames every linker fails it at horizon 30, the v003 hand cost included (2000 frames: 9 false links in 1002 test plants). Part of the false links are labelling artefacts that no linker can avoid: decoy targets whose true halves are 1 frame long (the donor half sits 3 px away), and plants over already fragmented tracks, where a separate same-crab fragment inside the deleted interval links to the plant (the one false link that pins the retrained v006 S1 threshold at 0.99 on 1000 frames). `compare` also checks at the baseline's own chosen horizon, which moved from 30 to 10, 30 and 5 across the windows, so its verdicts were not comparable between data sets
- **Repro:** `scripts/gap_scaling.py report` on `logs/gap_scaling_v007` (table "Promotion rule per window"); `role_scores(..., ('plant',))` for plants-only counts
- **Impact:** a zero-error rule on a hold-out that grows with the data rejects every candidate, and the pipeline threshold rule built on it (v006) drives the learned threshold to 0.99 on large data (43% test recall)
- **Regression test:** tests/test_gap_scaling.py::test_role_scores_matches_compare_on_committed_sweeps (plants-only scoring reproduces compare); no rule change was coded
- **Fix:** none to the rule; the v007 default was chosen on recall at comparable false links (docs/GAP_BRIDGING.md, 'v007 default'). Open: a precision target below 1.0 or a false-link rate per plant, decoy targets scored separately, and a fixed check horizon

## D-017 — hand-off README says the full videos are not included
- **Found:** 2026-12-23, bringing the v008 hand-off into the repository
- **Status:** wontfix in the copy (docs/handoff_v008/README.md is kept unedited); corrected in docs/handoff_v008/INTEGRATION.md
- **Where:** docs/handoff_v008/README.md, "Not included"
- **Symptom:** lists "full videos" as available on request, but `Crab_Cam_2_2.mp4` and `Crab_Cam_2_3.mp4` (11 GB each) are in the hand-off folder; they were added after its `SHA256SUMS` was written, so they have no checksum there
- **Repro:** `ls crab_handoff/*.mp4`; `grep -c mp4 crab_handoff/SHA256SUMS` lists only the two answer-key clips
- **Impact:** documentation only; the videos match the v007 pins (Cam 2_2 sha256 in demo/crab_cam2_2_middle_300/DEMO_COMPLETE.json, both byte counts in predictions/v007_best_body_first_v001/RUN_MANIFEST.json) and are pinned in docs/handoff_v008/SHA256SUMS.repo
- **Regression test:** none (documentation)
- **Fix:** none to the copy; tell the collaborator

## D-018 — the hand-off pilot keeps every keyframe's full grey image alive (OOM on a full video)
- **Found:** 2026-12-23, running the frozen pilot's `track` stage on all of Crab_Cam_2_3 (Slurm 20558597)
- **Status:** wontfix in the frozen copy (checks/female_temporal_pilot_v002/source/pilot.py is a provenance snapshot); worked around with memory
- **Where:** checks/female_temporal_pilot_v002/source/pilot.py, `stage_track`, keyframe loop (`c = g[...]`, `prev_a[i] = c`)
- **Symptom:** each keyframe's grey image `g` is a 7680×4320 float32 array (132.7 MB). The 32×32 appearance crop stored in `prev_a[i]` is a view into it, not a copy, so every track that ends keeps its last keyframe's whole image alive. Memory grows by about one image per keyframe, about 128 GB for a 28,800-frame video (960 keyframes)
- **Repro:** `STAGE=track sbatch --mem=96G jobs/v008_pilot_cpu.slurm ... --start 0 --stop 28800` is OOM-killed at keyframe 22380 with MaxRSS 100.7 GB (about 134 MB per keyframe read); the 3,600-frame pilot window (120 keyframes) fits in 48 GB
- **Impact:** memory only; outputs are unaffected. Full-video runs need about 1.4 × 10^-4 GB per frame of window plus overhead, or windowed runs
- **Regression test:** none (not fixed; frozen code)
- **Fix:** none in the copy (`prev_a[i] = c.copy()` would bound it); run with `--mem` ≥ 180G for a full video. Tell the collaborator

## D-019 — `bridge_gaps.py train` fails with an opaque scikit-learn error when a feature is all NaN
- **Found:** 2026-12-26, retraining the S1 scorer on female tracklets (Slurm 20814628; jobs/female_gap_bridging_v001.slurm `train`)
- **Status:** open (worked around)
- **Where:** scripts/gap_bridging/train.py, `run_from_args` → HistGradientBoostingClassifier.fit (no check on the selected feature columns)
- **Symptom:** `bridge_gaps: error: window shape cannot be larger than input array shape`, raised from sklearn's `_find_binning_thresholds`; the message does not say that a feature column is entirely NaN
- **Repro:** `bridge_gaps.py train --sweeps <5 hand_female sweeps of logs/female_gap_bridging_v001/sweeps/Crab_Cam_2_2> --features all --threshold-rule pipeline --out x.joblib` (female tracklets have one node, so heading_change, size_term, size_diff, side_product, side_term, abs_side_a and abs_side_b are NaN in every pair)
- **Impact:** any dataset without Shoulder/Claw cues cannot be trained with `--features all`; no wrong output, only a failed run
- **Regression test:** none yet (not fixed)
- **Fix:** none yet; a check before fitting that names the all-NaN columns would make the error clear. Workaround: pass `--features` a comma list without them (done in the female job)

## D-020 — mutable and call defaults in the sweep and a test fixture (latent)
- **Found:** 2026-12-27, first run of the new ruff gate (B006, B008)
- **Status:** fixed
- **Where:** scripts/bridge_gaps.py `sweep(holdout_gaps=list(...))`; tests/test_gap_bridging_train.py `make_sweep(cfg=BridgeConfig())`
- **Symptom:** a list default is shared by every call, so a caller that mutated it would change later calls; a call default is evaluated once at import
- **Repro:** `ruff check scripts/bridge_gaps.py tests/test_gap_bridging_train.py`
- **Impact:** none observed: `sweep` never mutates the list and `BridgeConfig` is a frozen dataclass; fixed so the gate starts clean
- **Regression test:** tests/test_gap_bridging_sweep.py::test_regression_D020_sweep_default_holdout_gaps_immutable
- **Fix:** tuple default `DEFAULT_HOLDOUT_GAPS`; `cfg: BridgeConfig | None = None` resolved inside `make_sweep`

## D-021 — the demo chunk test fails where the system ffprobe has only the openh264 decoder
- **Found:** 2026-12-27, simulating the CI checkout for the reorganization
- **Status:** wontfix in code (scripts/chunk_crab_demo.py and tests/test_crab_demo_chunks.py are sha256-pinned); gated in tests/conftest.py
- **Where:** scripts/chunk_crab_demo.py `probe` (`shutil.which('ffprobe') or '/usr/bin/ffprobe'`); tests/test_crab_demo_chunks.py::ChunkTests::test_real_packet_copy_including_partial_final_gop
- **Symptom:** `ffprobe ... returned non-zero exit status 1`; stderr `[libopenh264] Unable to create decoder`
- **Repro:** on a Della login node (FFmpeg 7.1.5, /usr/bin/ffprobe): `.venv/bin/python -m pytest tests/test_crab_demo_chunks.py -k partial_final`
- **Impact:** the test cannot run on hosts whose FFmpeg lacks the native H.264 decoder; chunk building there would fail the same way. Outputs already made are unaffected
- **Regression test:** none (environment); `ffprobe_decodes_h264()` in tests/conftest.py skips the test with this ID where the probe fails, and CI installs Ubuntu's ffmpeg so it runs there
- **Fix:** none in the pinned code; an ffprobe with the native decoder (Ubuntu's ffmpeg, or imageio-ffmpeg's bundled binary) makes it pass

## D-022 — a gap-bridging regression test asserts a CPU-dependent floating-point difference
- **Found:** 2026-12-27, first GitHub Actions run (PR #1): failed on the Python 3.11 and 3.13 runners, passed on 3.12 and on Della
- **Status:** fixed
- **Where:** tests/test_gap_bridging_assignment.py::LearnedCostTests::test_regression_probability_at_minimum_is_not_refused
- **Symptom:** `AssertionError: 0.04379204338437857 == 0.04379204338437857` from `assertNotEqual(-math.log(t), float(-np.log(t)))`
- **Repro:** run the test on a CPU where numpy's vectorized log rounds like libm at t = 0.9571529830729761 (GitHub's ubuntu-latest runners vary by machine)
- **Impact:** test only. The line was a precondition, that the two logs differ there; the behaviour checked after it (p equal to the minimum is linked, not refused) holds either way. CI failed by runner hardware
- **Regression test:** the same test, now without the precondition; it passes whether or not the two logs agree, and the property test below it still covers the rule for any t
- **Fix:** removed the platform-dependent precondition and recorded why in the test comment

## D-023 — committed link scorers stop loading once gap bridging moves into the package
- **Found:** 2026-12-27, phase 3a of the reorganization (moving `scripts/gap_bridging/` to `src/fiddler_crab/bridging/`)
- **Status:** fixed
- **Where:** src/fiddler_crab/bridging/scorer.py `load_scorer` (`joblib.load`); configs/tracking/link_scorer_*.joblib
- **Symptom:** `ModuleNotFoundError: No module named 'gap_bridging'` from `pickle.find_class` for every learned-cost run, sweep and train, including the v007 default
- **Repro:** after the move, `crab bridge run --observations demo/crab_cam2_2_middle_300/observations.parquet --out /tmp/x`
- **Impact:** would have broken the default pipeline (learned S1) and the golden test; no outputs were written with the broken loader. The seven committed `.joblib` files pickle `gap_bridging.scorer.SigmoidCalibrator` by module path, and their sha256 is recorded in the scorer manifests, so they cannot be re-saved
- **Regression test:** tests/bridging/test_gap_bridging_scorer.py::LegacyPickleTests::test_regression_D023_committed_scorers_load_after_package_move and ::test_regression_D023_legacy_name_roundtrip (Hypothesis over calibrator parameters)
- **Fix:** `scorer.legacy_module_names()` maps `gap_bridging` and `gap_bridging.scorer` to the package for the duration of `joblib.load` only, adds a name only when it is not already imported, and removes it afterwards. Paths in entries D-001 to D-022 are pre-reorganization; legacy/PATHMAP.json maps them to the current files

## D-024 — the duration figure looks for its data under src/ once it moves into the package
- **Found:** 2026-12-27, phase 3b of the reorganization (moving `scripts/plot_tracklet_durations.py` to `src/fiddler_crab/analysis/durations.py`)
- **Status:** fixed
- **Where:** src/fiddler_crab/analysis/durations.py `__main__` (`--root` default `Path(__file__).resolve().parents[1]`)
- **Symptom:** `FileNotFoundError: .../src/fiddler_crab/demo/crab_cam2_2_middle_2000/observations.parquet`
- **Repro:** after the move, `crab analyze durations --out /tmp/x` without `--root`
- **Impact:** the figure could not be rebuilt without passing `--root`; no output was written with the wrong root. The default was right only while the file sat one level below the repository
- **Regression test:** tests/analysis/test_durations.py::test_regression_D024_default_root_is_the_repository (runs the command from a temporary working directory; needs the committed-run data, so it is `data`-marked)
- **Fix:** the default is `fiddler_crab.paths.PROJECT_ROOT`, which every moved module uses instead of its own file position

## D-025 — `crab verify --update` reads the lockfile as one of its own receipts
- **Found:** 2026-12-27, phase 3b of the reorganization (adding the pins of a new test fixture)
- **Status:** fixed
- **Where:** src/fiddler_crab/io/receipts.py `scan` (every tracked `*.json` is a receipt, `legacy/PINS.json` included)
- **Symptom:** after the first `--update`, every rescan lists `legacy/PINS.json` as a receipt of the files it pins, and re-pins files it records under pre-move paths at their `legacy/` paths: on this repository `--update` rewrote about 600 lines of the lockfile for 8 new pins
- **Repro:** `crab verify --update` twice on a checkout that already has a lockfile; the second lock differs from the first
- **Impact:** a pin could never lapse: once locked, a file stayed pinned after the receipt that recorded it was deleted, because the lockfile itself recorded it. The committed lock already listed `legacy/PINS.json` among the receipts of 20 entries (each also had a real receipt, so no pin was held by the lockfile alone), and still keyed the 18 files moved in phase 2 by their old paths. `crab verify` (without `--update`) was unaffected
- **Regression test:** tests/test_receipts.py::test_regression_D025_scan_ignores_its_own_lockfile (rescan is idempotent) and ::test_regression_D025_pin_lapses_when_its_receipt_goes
- **Fix:** `scan` skips `LOCK_PATH`. The lock was regenerated once: the 20 self-references are gone and the 18 moved files are keyed by their current paths, with no hash changed; a second `--update` reproduces it byte for byte

## D-026 — identity-sheet tiles crash when the centre is far outside the frame
- **Found:** 2026-12-27, phase 3b (a new Hypothesis test of `draw_tile` while raising coverage of the moved review tools)
- **Status:** fixed
- **Where:** src/fiddler_crab/review/identity_sheets.py `draw_tile` (copy of the frame region into the padded crop)
- **Symptom:** `ValueError: could not broadcast input array from shape (38,70,3) into shape (0,0,3)`
- **Repro:** `draw_tile(np.zeros((64, 96, 3), np.uint8), (-90.0, -90.0), [], "")`: with no overlap the stop index goes negative and Python slicing counts it from the far edge
- **Impact:** none on outputs: tiles are centred on a track's own position, which is inside the frame, and partial overlaps were handled correctly. `blind_sample.crop` already had the guard
- **Regression test:** tests/review/test_identity_sheets.py::test_regression_D026_draw_tile_centre_off_the_frame, and the property test test_draw_tile_marks_only_inside (with the repro as an `@example`)
- **Fix:** copy the region only when the crop overlaps the frame, as `blind_sample.crop` does


## D-027 — the male EDA's correlation estimators are tested only under Slurm, and not the lines the run used
- **Found:** 2026-12-28, audit of the correlation-function code (`analyses/male_particle_eda_v001/`)
- **Status:** fixed (new CI suite; the pinned files are unchanged)
- **Where:** analyses/male_particle_eda_v001/test_analysis.py (asserts `SLURM_JOB_ID` at import; outside `testpaths`), and analysis.py `tests()`, `spatial()`, `motion()`
- **Symptom:** no CI job or local `pytest` run exercises any estimator. The pinned g(r) and time-mixed controls re-implement the normalizations that sit inline in `spatial()` (`analysis.py:257-258`; `tests()` also re-implements the translation weights), and the velocity autocorrelation in `motion()` (`analysis.py:188-198`) and the nearest-other distance of the speed table (`analysis.py:297`) have no test at all
- **Repro:** change `g = corrected/(ntotal*np.pi...` to `2*ntotal`, or `vt` to an overlapping window: all 16 pinned tests and `tests()` still pass
- **Impact:** none found in the October run (the new end-to-end tests pass on the pinned code), but a wrong normalization would not have been caught
- **Regression test:** tests/analysis/test_particle_eda_estimators.py (sections 6 and 7 call `spatial` and `motion` on synthetic patterns with known answers; 7 seeded mutations of the estimators, including both repros, each fail at least one test)
- **Fix:** the new module loads the pinned `analysis.py` by path and runs in the CI `test` job

## D-028 — `acf` can return correlations larger than one
- **Found:** 2026-12-28, audit of the correlation-function code
- **Status:** open in the pinned file; fixed in the port `src/fiddler_crab/analysis/correlations.py` (2026-12-28; regression test `tests/analysis/test_correlations.py::test_regression_D028_acf_bounded_by_one`)
- **Where:** analyses/male_particle_eda_v001/analysis.py:85-92 (`acf`)
- **Symptom:** the lag-k covariance is averaged over T-k terms but the variance over T, so the estimate is not bounded by one and the ACF is not positive semi-definite
- **Repro:** `acf(np.r_[10, np.zeros(8), 10.], 9)[-1] == 4.0`
- **Impact:** negligible in the report: lags stop at 120 of 960 sampled frames, so the two normalizations differ by at most 14%, and the plotted curves are smooth and below one. It matters for short series or lags near T
- **Regression test:** tests/analysis/test_particle_eda_estimators.py::test_regression_D028_acf_bounded_by_one (strict xfail until fixed)
- **Fix:** none in the pinned file. A port should divide both by T (the standard biased estimator) or both by T-k and say so

## D-029 — the minute-block bootstrap has a 28-frame seventeenth block
- **Found:** 2026-12-28, audit of the correlation-function code
- **Status:** open in the pinned file; fixed in the port `src/fiddler_crab/analysis/correlations.py` (2026-12-28; regression test `tests/analysis/test_correlations.py::test_regression_D029_blocks_are_equal`)
- **Where:** analyses/male_particle_eda_v001/analysis.py:95-102 (`bootstrap_mean`)
- **Symptom:** 28,800 frames at 1001/30000 s are 16.02 minutes; `np.minimum(minute, 16)` makes 16 blocks of ~1,798 frames and one of 28, and the resampler draws all 17 with equal probability
- **Repro:** `np.bincount(np.minimum((np.arange(28800) * 1001 / 30000 / 60).astype(int), 16))[-1] == 28`
- **Impact:** small: a draw of the sliver adds almost no weight, so the effective block count is ~16 and the MSD intervals are slightly wide. With 300 draws, the 2.5% and 97.5% quantiles also carry Monte Carlo noise
- **Regression test:** tests/analysis/test_particle_eda_estimators.py::test_regression_D029_blocks_are_whole_minutes (strict xfail until fixed)
- **Fix:** none in the pinned file. A port should fold the remainder into block 15 (`np.minimum(minute, 15)`) or draw blocks with probability proportional to length

## D-030 — importing the male EDA changes global matplotlib settings
- **Found:** 2026-12-28, writing CI tests for the correlation-function code
- **Status:** open (worked around)
- **Where:** analyses/male_particle_eda_v001/analysis.py:10-11, 25-26 (`matplotlib.use('Agg')` and `plt.rcParams.update` at import)
- **Symptom:** after the import, `axes.spines.top/right`, `figure.dpi` and the backend are changed for every later figure in the same process
- **Repro:** compare `dict(matplotlib.rcParams)` before and after `exec_module` of the file
- **Impact:** none on the October run (a standalone process). In a shared test process it would restyle other tests' figures
- **Regression test:** none (the loader in tests/analysis/test_particle_eda_estimators.py imports inside `matplotlib.rc_context()`)
- **Fix:** none in the pinned file. A port should set the style inside its plotting functions

## D-031 — the time-mixed baseline pairs a crab with itself
- **Found:** 2026-12-28, male/female correlation comparison (`crab analyze correlations`)
- **Status:** open in the pinned file (disclosed in its report); fixed in the port
- **Where:** analyses/male_particle_eda_v001/analysis.py `spatial()` (time-mixed pairs), and the first draft of `spatial_stats` in src/fiddler_crab/analysis/correlations.py
- **Symptom:** the baseline pairs every crab at t with every crab at t + 10-30 s, the crab itself included. A sedentary crab adds a pair at r ~ 0 to the baseline but never to the same-time histogram, so R(r) is pushed below one out to the displacement scale (rms ~ 40-60 px at 10 s here), which reads as short-range avoidance
- **Repro:** crabs that never move: R(r < 100 px) is well below 1 with self-pairs and exactly 1 without
- **Impact:** on the v008 window the same-sex R averaged over 50-100 px rose from 0.71-0.82 to 0.85-0.94 (both sexes, both cameras) once self-pairs were left out; the report already warns that its time-mixed reference "includes persistent self positions"
- **Regression test:** tests/analysis/test_correlations.py::test_regression_D031_mixed_baseline_leaves_out_self_pairs, ::test_regression_D031_sedentary_crabs_give_r_of_one_not_below
- **Fix:** `mixed_histogram` drops pairs with one trajectory id from the within-sex baseline and from its pair total. A crab whose trajectory broke can still meet itself under another id

## D-032 — alpha2 is NaN for tiny but non-zero displacements
- **Found:** 2026-12-28, CI Hypothesis profile on tests/analysis/test_correlations.py
- **Status:** fixed in the port; open in the pinned file (analyses/male_particle_eda_v001/analysis.py `displacement_stats`, same arithmetic)
- **Where:** src/fiddler_crab/analysis/correlations.py `displacement_moments`
- **Symptom:** `mean(r2**2) / (2 * msd**2)` underflows to 0/0 when steps are ~1e-160 px, giving NaN and a RuntimeWarning although MSD > 0
- **Repro:** `displacement_moments(np.full((2, 2), 1e-160))[1]` is NaN
- **Impact:** none on real data (steps are 0 or far above 1e-150 px); it surfaced as a test warning
- **Regression test:** tests/analysis/test_correlations.py::test_regression_D032_alpha2_survives_tiny_displacements
- **Fix:** scale by the MSD before squaring: `mean((r2 / msd)**2) / 2 - 1`

## D-033 — `crab verify` cannot accept a file tracked again at its old, moved path
- **Found:** 2026-12-30, merging `sam` into `my-code` (branch `sync/sam-into-my-code`)
- **Status:** fixed
- **Where:** src/fiddler_crab/io/receipts.py `resolve`, `verify`, `unrecorded`
- **Symptom:** every PATHMAP lookup assumed an old path is gone. With a copy back at its old path (my-code's female workflow imports `pipeline_common` and 11 other frozen modules from `scripts/`), `scan` pinned the copy under the old path, `verify` then hashed the legacy/ copy instead ("pinned file changed: legacy/...") and `unrecorded` mapped the lock's paths but not the fresh scan's, so `crab verify --update` followed by `crab verify` always failed ("new pin not in legacy/PINS.json")
- **Repro:** move `scripts/run.py` to `legacy/run.py` with a PATHMAP entry, restore `scripts/run.py`, scan, verify
- **Impact:** no wrong pass: it failed closed. It blocked keeping the 12 modules at their old paths for my-code's workflow
- **Regression test:** tests/test_receipts.py::test_regression_D033_file_restored_at_its_old_path_verifies
- **Fix:** `current_path`: a recorded path is itself while tracked and its PATHMAP move only otherwise, used by all three. No change on `sam`, where no old path is tracked (its tree verifies with 0 problems under the fix)
