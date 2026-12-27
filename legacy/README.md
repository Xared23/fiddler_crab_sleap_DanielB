# Frozen code (`legacy/`)

[Documentation index](../docs/README.md) · [Testing and pinned files](../docs/TESTING.md)

This folder holds code that produced committed results and is no longer part
of the active pipeline: the v004/v007 training, prediction and demo scripts,
their tests, the old Slurm jobs, the root-level shell and YAML files, and the
v007 configs. It moved here in phase 2 of the 2026-12 reorganization
(`git mv`, byte-identical).

## Rules

- **Never edit a file here.** Many are sha256-pinned by run receipts
  (`PINS.json`), and some re-check their own hash at run time.
- **Nothing here is re-run.** The scripts work out the project root from their
  own location and import each other from `scripts/`. From `legacy/` they find
  neither the inputs nor some of their imports. To redo a historical run, check
  out the tag `pre-reorg-2026-12`, where every file is at its original path.
- **The tests here are not collected.** `pytest` only looks in `tests/`. They
  test frozen code, and `crab verify` already guarantees that the code's bytes
  have not changed.
- Lint still runs on these files. Rules they already broke carry per-file
  ignores in `pyproject.toml`.

## Files

| File | What it is |
|---|---|
| `PINS.json` | Every pinned file (a receipt records its current sha256), plus recorded hashes that belong to older versions of a file. Written by `crab verify --update`. |
| `PATHMAP.json` | Old path → new path for every file that moved, so receipts written before the move still verify. Docs that cite an old path resolve through it too. |
| `scripts/` | Frozen scripts formerly in `scripts/`. |
| `tests/` | Their tests, formerly in `tests/`. |
| `jobs/` | Slurm and shell jobs formerly in `jobs/`. Most hard-code the original owner's root (`/scratch/gpfs/WBIALEK/db8682/...`). |
| `root/` | Shell scripts, SLEAP YAML configs and `env.sh` formerly at the project root. |
| `configs/` | The v007 training configs and the v007 prediction and dataset configs. |

## Still to come (phase 3)

Some pinned modules are still imported by active code, so they stay in
`scripts/` until the `fiddler_crab` package has tested copies of them:
- `pipeline_common.py`: since phase 3a gap bridging uses the tested copies in
  `fiddler_crab.io.receipts` (tests/test_receipts_equivalence.py); it stays for
  `prediction_finalize.py`, which imports it;
- `prediction_finalize.py` (the female observation tables);
- `v008_pilot_runner.py` (v008 predictions);
- `body_first_tracklets.py` and `legacy_dataset/` (male tracklets).

They move here once the package's copies pass golden-equivalence tests.
