# Frozen code (`legacy/`)

[Documentation index](../docs/README.md) · [Testing and pinned files](../docs/TESTING.md)

This folder holds code that produced committed results and is no longer part
of the active pipeline: the v004/v007 training, prediction and demo scripts,
their tests, the old Slurm jobs, the root-level shell and YAML files, and the
v007 configs. It moved here in phases 2 and 3c of the 2026-12 reorganization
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

## Packaged copies (phase 3)

The last pinned modules still in use moved here in phase 3c, once the
`fiddler_crab` package had copies that pass golden-equivalence tests against
them (loaded by file path from this folder):

| Frozen here | Package copy | Equivalence test |
|---|---|---|
| `scripts/pipeline_common.py` | `fiddler_crab.io.receipts` | `tests/test_receipts_equivalence.py` |
| `scripts/prediction_finalize.py` (schemas) | `fiddler_crab.io.schema` | `tests/test_schema_equivalence.py` |
| `scripts/prediction_finalize.py` (`derive_tracks`) | `fiddler_crab.tracklets.male` | `tests/tracklets/test_male_equivalence.py` |
| `scripts/body_first_tracklets.py`, `scripts/legacy_dataset/tracklets.py` | `fiddler_crab.tracklets.body_first` | `tests/tracklets/test_body_first_equivalence.py` |
| `scripts/v008_pilot_runner.py` | `fiddler_crab.predict.v008`, `fiddler_crab.tracklets.female_pilot` | `tests/predict/test_v008_equivalence.py` |

`scripts/legacy_dataset/{audit,export,publish,report}.py` (the 2026-10 legacy
dataset build, whose jobs are already in `jobs/`) came along with the pinned
`tracklets.py`; their tests are in `tests/legacy_dataset/`.
