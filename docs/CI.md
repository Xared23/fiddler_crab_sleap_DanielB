# Continuous integration

[Documentation index](README.md) · [Testing](TESTING.md)

`.github/workflows/ci.yml` runs on GitHub Actions:
- on every pull request into `sam`;
- on every push to `sam`;
- by hand (Actions tab, "Run workflow");
- weekly, on Monday 06:17 UTC, to catch dependency drift.

A newer push to the same branch cancels the run in progress.

## Jobs

| Job | What it runs | Fails when |
|---|---|---|
| `lint` | `ruff check .` | any finding |
| `types` | `mypy` on `src/fiddler_crab` | any error |
| `tests` (Python 3.11, 3.12, 3.13) | `pytest -n auto -m "not data and not gpu and not golden"` with coverage; Hypothesis profile `ci` | any failure; coverage of `fiddler_crab` below the floor |
| `golden` | `pytest -m golden`: the 300-frame demo bridging result (822 links, 359 trajectories), the female path on the 200-frame pilot slice (observations, S1 bridging, pilot agreement, female-link), and equivalence of the package's copies with pinned code | any drift |
| `receipts` | `crab verify` | a pinned file changed, moved without a `legacy/PATHMAP.json` entry, or a new pin is missing from `legacy/PINS.json` |
| `hygiene` | `tools/check_hygiene.py` | a file over 1 MB added outside `tests/fixtures/`; a relative Markdown link that reaches neither a tracked file nor ignored data; a runnable file hard-coding the original owner's root outside `legacy/` |

The `tests` job installs Ubuntu's `ffmpeg`, so the demo chunk test runs there
(it skips on Della login nodes; DEFECTS.md D-021). The coverage report from
Python 3.13 is kept as an artifact for 14 days. The coverage floor
(`fail_under` in `[tool.coverage.report]`, pyproject.toml) is 92 %: the 94 %
measured when gap bridging moved into the package (phase 3a), minus 2 points.
Raise it as coverage grows; do not lower it to make a PR pass.

## What CI does not check

The CI runners have no videos, models, full predictions or GPU:
- tests marked `data` or `gpu` skip there;
- so do the three `torch` test modules, because no GPU extra is installed.

Before merging a PR that changes pipeline outputs, run the full suite on Della:

```bash
mkdir -p logs/tests && CRAB_REQUIRE_DATA=1 sbatch jobs/run_tests.slurm
```

Put the job id in the PR description; the PR template asks for it.

## Checkout size

The repository tracks about 3 GB of outputs from before the data policy
(`docs/DATA.md`). CI uses a sparse, blob-filtered checkout of about 200 MB. It
holds code, tests, configs, docs, receipts, the two demo observation tables
and the 300-frame demo's raw `.predictions.slp` (2 MB; the male tracker and
`crab run` tests use it).
The list is the `SPARSE` block at the top of the workflow. A test that needs
another tracked file must either use a small fixture under `tests/fixtures/` or
add the path to `SPARSE`.

## Supply chain

- Actions are pinned to commit SHAs, with the tag in a comment.
- Dependabot (`.github/dependabot.yml`) opens weekly grouped PRs into `sam`
  for the actions and for `uv.lock`.
- pre-commit hook revisions are pinned to tags. Update them with
  `.venv/bin/pre-commit autoupdate` when ruff in `uv.lock` moves.
- The workflow token is read-only (`permissions: contents: read`).

## Branch protection (repository settings; needs admin rights)

On GitHub, go to Settings → Branches → Add rule for `sam`:
- Require a pull request before merging, with 1 approval.
- Require status checks to pass:
  - `lint (ruff)`;
  - `types (mypy)`;
  - `tests (Python 3.11)`, `tests (Python 3.12)`, `tests (Python 3.13)`;
  - `golden outputs`;
  - `receipts (pinned files)`;
  - `hygiene (large files, links, hard-coded roots)`.
- Require branches to be up to date before merging.
- Do not allow force pushes or deletions.

The repository owner (`Xared23`) or an admin must set this. The checks only
appear in the list after the workflow has run once.
