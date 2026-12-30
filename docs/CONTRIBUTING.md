# Contributing

[Documentation index](README.md) · [Architecture](ARCHITECTURE.md) · [Data policy](DATA.md) ·
[Testing](TESTING.md) · [CI](CI.md)

Two people work on this pipeline (Sam on `sam`, Daniel on `my-code`). Both
work through pull requests into `sam`, the integration branch. `main` is
left as it was.

## Workflow

1. Branch from the latest `sam`: `git switch sam && git pull && git switch -c <topic>`.
2. Make small commits that say why. Keep moves (`git mv`) in their own commit,
   so the edits that follow show up as a diff.
3. Run the local checks (below), push, and open the pull request **with an
   explicit base**:
   `gh pr create --repo Xared23/fiddler_crab_sleap_DanielB --base sam --head <topic>`.
   - Stacked branches still target `sam`. GitHub does not always retarget a
     PR whose base branch was merged.
   - Without a default repository, `gh` needs the `--repo` flag. To set one
     once per checkout: `gh repo set-default Xared23/fiddler_crab_sleap_DanielB`.
4. The other person reviews. CI must be green, and the PR template's checklist done.
5. Merge, then delete the branch.

**Hand-offs** (models, labels, pilots) arrive as pull requests too:
- code goes into `src/fiddler_crab/`, with tests;
- small files are committed;
- large files are listed by sha256 ([DATA.md](DATA.md));
- the collaborator's own notes are kept unedited under `docs/handoff_*`;
- frozen reference code stays byte-identical and is loaded by path with a
  sha256 check, as `crab tracklets female-pilot` loads `pilot.py`.

## Local checks

```bash
.venv/bin/ruff check . && .venv/bin/mypy
OMP_NUM_THREADS=1 .venv/bin/python -m pytest -n 4 --cov          # about 1 min on a login node
.venv/bin/crab verify && .venv/bin/python tools/check_hygiene.py --base origin/sam
```

Before merging a change to pipeline outputs, run the data and GPU tests on Della
and put the job id in the PR:

```bash
mkdir -p logs/tests && CRAB_REQUIRE_DATA=1 sbatch jobs/run_tests.slurm
```

## Adding or changing a stage

- **Code.** A stage is a module under `src/fiddler_crab/` with its argparse in
  the `__main__` block, registered as a two-word command in `cli.SCRIPTS`.
  `crab run` reaches it through a builder in `pipeline/stages.py`, which says:
  - the command;
  - the upstream stages it needs;
  - the external files it reads;
  - the package parts whose code decides whether its receipt is current.
- **Run file.** Add the stage's parameters to a run file in `configs/pipeline/`,
  and describe what it reads and writes in [ARCHITECTURE.md](ARCHITECTURE.md).
- **Tests.**
  - A unit test that needs no data, so CI holds the 92 % coverage floor.
  - A golden test if it reproduces a committed result.
  - A `data`-marked test for the real inputs.
- **Style.** House style: shebang, a module docstring signed with author and
  date, banner sections, type hints, at least two checks per function, and
  Hypothesis for numeric, array or string inputs.
- **Defects.** Every defect found goes in `DEFECTS.md`, and its fix gets a
  `test_regression_D###_*` test that failed before the fix.

## Never

- Edit a file under `legacy/`, a sha256-pinned file, or a frozen `*/source/*` copy.
- Rewrite pushed history, or force-push `sam`.
- Commit an output over 1 MB ([DATA.md](DATA.md)).
- Feed vision-model calls back as labels. They stay in `vlm_*` columns
  ([VLM_PLAN.md](handoff_v008/VLM_PLAN.md), step 4).
