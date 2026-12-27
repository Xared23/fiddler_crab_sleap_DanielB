## What changed and why

<!-- One or two sentences. Link the issue or hand-off this answers. -->

## Pipeline stage(s)

- [ ] predict  - [ ] tracklets  - [ ] gap bridging  - [ ] vision-model check  - [ ] analysis  - [ ] tooling / docs only

## Outputs

- [ ] No pipeline output changes (refactor, docs, tests).
- [ ] Outputs change: attach before/after numbers or the receipt diff (`STAGE_COMPLETE.json` of the
      `crab run` stages affected), and say which runs must be redone.

## Checks

- [ ] CI is green (lint, types, tests on 3.11-3.13, golden, receipts, hygiene).
- [ ] New or changed functions have tests (Hypothesis for numeric/array/string inputs); every fixed defect is in `DEFECTS.md` with a `test_regression_D###_*` test.
- [ ] If outputs change: the Della suite was run with data and GPU (`mkdir -p logs/tests && CRAB_REQUIRE_DATA=1 sbatch jobs/run_tests.slurm`) and passed. Job id:
- [ ] No file over 1 MB added outside `tests/fixtures/` (outputs live on /scratch; see `docs/DATA.md`).
- [ ] Pinned files untouched, or `legacy/PINS.json` / `legacy/PATHMAP.json` updated on purpose (`crab verify`).
