# Data policy: where outputs live and what git tracks

[Documentation index](README.md) · [Architecture](ARCHITECTURE.md) · [Contributing](CONTRIBUTING.md)

## The rule

**Git tracks code, configs, docs, receipts and small fixtures. It does not
track new outputs over 1 MB.**

The CI `hygiene` job (`tools/check_hygiene.py`) fails a pull request that
adds a file over 1 MB outside `tests/fixtures/`. The pre-commit hook
`check-added-large-files` catches the same thing locally.

About 3 GB of outputs were committed before this rule (the 2,000-frame demo
chunks, v007 dataframes, pilot outputs). They stay in history, which is not
rewritten. Nothing new joins them.

## Where outputs go

| What | Where | In git |
|---|---|---|
| `crab run` outputs | `<output_root>/`, default `outputs/<run_id>/` (git-ignored) | no; `STAGE_COMPLETE.json` and summaries can be copied into `checks/` when a result is reported |
| v008 prediction chunks | `predictions/v008_<cam>/<sex>_t<thr>/` | the npz chunks are ignored; manifests are tracked |
| Model checkpoints | `models/**/best.ckpt` | no; manifests and configs are tracked, sha256 in `docs/handoff_v008/SHA256SUMS.repo` |
| Videos | `crab_vids/*.mp4` | no; `*.mp4` is ignored except the committed demo clips |
| Blind-sample strips | `checks/female_blind_labels_v001/items/` | no; pinned in `PAYLOAD_SHA256SUMS` |
| Small test inputs | `tests/fixtures/` (under 10 MB in total) | yes, with a `SOURCE.json` receipt naming their sources |

For a large run, point `output_root` at scratch space outside the checkout,
for example `/scratch/gpfs/<group>/<user>/crab_runs/<run_id>`. The receipts
record project files by relative path and other files by absolute path. A run
folder can be moved together with its run file, as long as the inputs stay
where they are.

## Reporting a result

When a run's numbers go into a document:
1. copy its small summary files (`STAGE_COMPLETE.json`, `agreement.json`,
   `*_COMPLETE.json`, CSV tables under 1 MB) into a `checks/<name>/` folder;
2. write a README there that names the run file, the commit and the job id;
3. list any large payloads by sha256 (`PAYLOAD_SHA256SUMS`) instead of committing them.

`crab verify` then guards every file those receipts pin.

## Pinned files

A file whose sha256 is recorded by a committed receipt is pinned
(`legacy/PINS.json`). It must not change. Code that is pinned and still in use
is copied into the package with a golden-equivalence test, and the original
moves byte-identical into `legacy/` ([legacy/README.md](../legacy/README.md),
[Testing](TESTING.md)).
