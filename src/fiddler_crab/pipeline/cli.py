#!/usr/bin/env python3

"""
``crab run``: run (or report) every stage of a run file, skipping stages whose receipt is current.

    crab run configs/pipeline/demo300_male_v001.yaml             # run what is stale
    crab run configs/pipeline/demo300_male_v001.yaml --dry-run   # report only
    crab run RUN.yaml --only female_obs female_bridge            # allow only these stages to run

Exit status: 0 when every step is done, 2 when a step is blocked (for
example: GPU chunks still to make) or not selected, 1 when a command failed.

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import argparse
from pathlib import Path
from typing import List, Optional

# ----- local modules -----
from fiddler_crab.pipeline.config import STAGE_NAMES, load_run
from fiddler_crab.pipeline.runner import run_plan, summary

# ============================================================
# CONSTANTS
# ============================================================

EXIT_FAILED, EXIT_INCOMPLETE = 1, 2
SELECTABLE = tuple(s for s in STAGE_NAMES if s != "predict") + ("predict_female", "predict_male")

# ============================================================
# ENTRY POINT
# ============================================================


def build_parser() -> argparse.ArgumentParser:
    """Arguments of ``crab run``."""
    parser = argparse.ArgumentParser(prog="crab run", description=__doc__.split("\n\n")[0])
    parser.add_argument("config", type=Path, help="run YAML (configs/pipeline/<run>.yaml)")
    parser.add_argument("--dry-run", action="store_true", help="report each stage's state; run nothing")
    parser.add_argument("--only", nargs="+", choices=SELECTABLE, metavar="STAGE",
                        help=f"stages allowed to run ({', '.join(SELECTABLE)})")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """Parse, run the plan, print one line per step; returns the exit status."""
    args = build_parser().parse_args(argv)
    config = load_run(args.config)
    outcomes = run_plan(config, only=args.only, dry_run=args.dry_run)
    print(summary(outcomes), flush=True)
    statuses = {o.status for o in outcomes}
    if "failed" in statuses:
        return EXIT_FAILED
    finished = statuses <= {"done", "ran"} or (args.dry_run and statuses <= {"done", "would run"})
    return 0 if finished else EXIT_INCOMPLETE
