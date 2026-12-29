# Testing, lint and pinned files

[Documentation index](README.md) · [Continuous integration](CI.md)

## Set up once

```bash
uv sync --extra train          # project + dev tools (pytest, ruff, mypy, ...) + GPU extra
.venv/bin/pre-commit install   # optional: lint and receipt check before each commit
```

`uv sync` installs the `dev` dependency group by default. Leave out
`--extra train` on a machine without a GPU (CI does). Keep the uv cache off
`/home` on Della: `export UV_CACHE_DIR=/scratch/gpfs/$USER/.uv_cache`.

## Run the checks

| Check | Command | Time |
|---|---|---|
| Lint | `.venv/bin/ruff check .` | 1 s |
| Types | `.venv/bin/mypy` (checks `src/fiddler_crab`; modules moved with pre-existing errors are listed in `[[tool.mypy.overrides]]` until cleaned) | 10 s |
| Tests, as in CI | `.venv/bin/python -m pytest -n 4 -m "not data and not gpu"` | about 1 min |
| Coverage, as in CI | add `--cov` to the test command (fails below the 92 % floor) | about 1 min |
| Golden outputs | `.venv/bin/python -m pytest -m golden` | about 1 min |
| Pinned files | `.venv/bin/crab verify` | 1 s |
| Repository hygiene | `.venv/bin/python tools/check_hygiene.py --base origin/sam` | 2 s |
| Everything, with data and GPU | `mkdir -p logs/tests && sbatch jobs/run_tests.slurm` | about 5 min |

On a login node, keep `-n 4` (or fewer) and `OMP_NUM_THREADS=1`: a single
process over about 25 CPU-minutes gets killed.

## Markers

Registered in `pyproject.toml` and enforced with `--strict-markers`:

- `slow`: more than a few seconds; still runs in CI.
- `golden`: pins reference outputs: the 300-frame male demo bridging result,
  the female path on the 200-frame pilot slice (`tests/bridging/test_female_golden.py`),
  and the copies of pinned code, each run against the frozen original in
  `legacy/scripts/` (loaded by `tests/frozen.py`): `tests/test_receipts_equivalence.py`,
  `tests/test_schema_equivalence.py`, `tests/tracklets/test_body_first_equivalence.py`,
  `tests/tracklets/test_male_equivalence.py` and
  `tests/predict/test_v008_equivalence.py`. It has its own CI job.
- `data(*paths)`: needs project-relative files a CI checkout does not have.
  `@pytest.mark.data("crab_vids/Crab_Cam_2_3.mp4")` skips the test when the
  file is absent. With `CRAB_REQUIRE_DATA=1` the skip becomes a failure, so a
  Della run cannot pass with inputs missing.
- `gpu`: needs CUDA. Skipped without one unless `CRAB_REQUIRE_GPU=1`.

Two further gates in `tests/conftest.py` cover sha256-pinned test files,
which cannot be edited:
- the three test modules that import `torch` are not collected without the
  `train` extra (the report header lists them);
- the demo chunk test skips where the system `ffprobe` cannot decode H.264
  (DEFECTS.md D-021).

## Writing tests

- Plain `test_*` functions with bare `assert` for new code. Existing
  `unittest` classes stay as they are.
- Use Hypothesis (`@given`) for every function that takes numbers, arrays or
  strings. CI runs the `ci` profile (derandomized, no deadline), selected with
  `HYPOTHESIS_PROFILE=ci`.
- Every defect goes in `DEFECTS.md` when found. Its fix gets a test named
  `test_regression_D###_<slug>` that fails before the fix.
- Never compare floats with `==`; use `numpy.testing` or `pytest.approx`.
- Tests live in one folder per package part (`tests/bridging/`, `tests/pipeline/`,
  `tests/vlm/`, ...). Tests that decode video use the synthetic stripe video of
  `tests/video_fixtures.py` (imported by that folder's `conftest.py`).
- Frozen analysis code outside `legacy/` (`analyses/*/`) is tested by loading the
  pinned file by path from `tests/analysis/`, e.g. `test_particle_eda_estimators.py`
  for the male EDA's correlation estimators. Its defects stay unfixed in the pinned
  file and are marked `xfail(strict=True)` with their DEFECTS.md number.
- `crab run` is tested end to end on committed inputs only
  (`tests/pipeline/test_runner.py`): the male run file on the 300-frame demo,
  and the female chain on the pilot fixture.
- Test inputs: synthetic generators (`tests/bridging/gap_bridging_fixtures.py`), the
  tracked 300-frame demo (`demo/crab_cam2_2_middle_300/observations.parquet`,
  and its raw `.predictions.slp` for the male tracker),
  or small files under `tests/fixtures/` (git-tracked, under 10 MB in total).
  `tests/fixtures/female_cam2_3_20400_20600/` (1.4 MB) is frames 20400–20600 of
  the Cam 2_3 v008 female pilot, cut by `tools/make_female_fixture.py`, which
  records its sources' sha256 in `SOURCE.json` and rebuilds it byte for byte.

## Lint rules

`ruff check` runs on all code. It enforces defect classes only:
- pyflakes `F`;
- syntax errors `E9`;
- `E101`;
- mutable or call defaults `B006`/`B008`;
- `raise ... from` inside `except`: `B904`.

There is no formatter gate, because `ruff format` conflicts with the house
style (the blank line after `if __name__ == "__main__":`, banner spacing). New
code follows the `python-pro` template.

## Pinned files and `crab verify`

Run receipts (`*COMPLETE*.json`, `RUN_MANIFEST*.json`, `SHA256SUMS` lists and
similar) record the sha256 of the code and inputs that made a result. A file
whose bytes match a receipt is **pinned**. Editing it would detach the result
from its code, and some pinned scripts re-check themselves at run time.

- `legacy/PINS.json` lists every pinned file. It also lists every recorded hash
  that belongs to an older version of a file, so those are accepted.
- `crab verify` fails if a pinned file changed or disappeared, or if a new
  receipt pins something not yet in the lockfile.
- After adding a receipt on purpose, run `crab verify --update` and commit
  `legacy/PINS.json` with it; the PR diff then shows the new pins.
- A pinned file that has to move gets an entry in `legacy/PATHMAP.json`
  (old path to new path), so old receipts still verify.
- Pinned files carry per-file lint ignores in `pyproject.toml` rather than
  edits.
