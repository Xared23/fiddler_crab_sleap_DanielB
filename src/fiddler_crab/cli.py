#!/usr/bin/env python3

"""
The ``crab`` command: one entry point for every pipeline stage.

Subcommands so far::

    crab verify            # check pinned files against legacy/PINS.json
    crab run RUN.yaml      # every stage of a run, skipping current ones; `crab run -h`
    crab verify --update   # rewrite the lockfile after adding receipts on purpose
    crab bridge run ...    # score-based gap bridging (run, fit, sweep, pool,
                           # export, train, compare, audit); `crab bridge -h`
    crab predict v008 ...                 # GPU: v008 inference in resumable chunks
    crab tracklets male ...               # body-first male tracklets from a .slp
    crab tracklets female-pilot ...       # the frozen female pilot on v008 chunks
    crab bridge female-link ...           # female pilot joins over 11-30 frames
    crab tracklets female-obs ...         # female pilot -> observation table
    crab analyze female-agreement ...     # bridging links vs the pilot's links
    crab analyze durations ...            # tracklet-duration figure and CSV
    crab analyze correlations RUN ...     # male/female correlation functions, with bands
    crab analyze correlation-figures DIR  # figures of those curves
    crab review blind-sample ...          # blind labelling strips (needs video)
    crab review identity-sheets ...       # identity-across-gaps sheets (needs video)
    crab review burrows ...               # burrow labels vs a video over time (needs video)
    crab vlm call ...                     # vision-model calls on blind strips
    crab vlm score ...                    # VLM calls vs blind human labels, per flag group

The two-word commands run their module as ``__main__``, so each keeps its own
argparse block and ``python -m <module>`` works the same way.

How the stages fit together: docs/ARCHITECTURE.md.

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import argparse
import importlib
import runpy
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

# ----- local modules -----
from fiddler_crab import __version__
from fiddler_crab.io import receipts

# ============================================================
# SUBCOMMANDS
# ============================================================


def find_root(start: Path) -> Path:
    """Nearest ancestor of ``start`` that is a git checkout with a pyproject.toml."""
    assert start.exists(), start
    for cand in [start, *start.parents]:
        if (cand / ".git").exists() and (cand / "pyproject.toml").is_file():
            return cand
    raise SystemExit(f"no project root (git checkout with pyproject.toml) above {start}")


def cmd_verify(args: argparse.Namespace) -> int:
    """Check, or with --update rewrite, the pinned-file lockfile."""
    root = find_root(args.root.resolve())
    lock_path = root / receipts.LOCK_PATH
    pathmap = receipts.load_json(root / receipts.PATHMAP_PATH, {})
    assert isinstance(pathmap, dict), "PATHMAP.json must be an object"
    if args.update:
        lock = receipts.scan(root, pathmap)
        receipts.atomic_json(lock_path, lock.to_json())
        print(f"wrote {lock_path}: {len(lock.pinned)} pinned files, "
              f"{len(lock.historical)} historical hashes", flush=True)
        return 0
    if not lock_path.is_file():
        print(f"missing {lock_path}; run `crab verify --update`", file=sys.stderr, flush=True)
        return 1
    value = receipts.load_json(lock_path, {})
    assert isinstance(value, dict), lock_path
    lock = receipts.Lock.from_json(value)
    problems = receipts.verify(root, lock, pathmap)
    for line in problems:
        print(f"FAIL {line}", file=sys.stderr, flush=True)
    status = "FAILED" if problems else "OK"
    print(f"receipts {status}: {len(lock.pinned)} pinned files, {len(problems)} problems", flush=True)
    return 1 if problems else 0


COMMANDS: Dict[str, Callable[[argparse.Namespace], int]] = {"verify": cmd_verify}
# Commands with their own parser: every argument after the name goes to the
# module's ``main(argv)``. Imported on use, so `crab verify` needs no numerics.
PASSTHROUGH: Dict[str, str] = {"bridge": "fiddler_crab.bridging.cli", "run": "fiddler_crab.pipeline.cli"}
# Two-word commands whose module is a script: (group, name) -> (module, help).
# Matched before PASSTHROUGH, so `crab bridge female-link` is not a bridge run.
SCRIPTS: Dict[Tuple[str, str], Tuple[str, str]] = {
    ("predict", "v008"): ("fiddler_crab.predict.v008",
                          "GPU: v008 inference of one sex over a window, in resumable chunks"),
    ("tracklets", "male"): ("fiddler_crab.tracklets.male",
                            "body-first male tracklets from a raw .predictions.slp"),
    ("tracklets", "male-v008"): ("fiddler_crab.tracklets.male_v008",
                                 "body-first male tracklets from a window of v008 male chunks"),
    ("tracklets", "female-pilot"): ("fiddler_crab.tracklets.female_pilot",
                                    "the frozen female pilot's track stage on v008 chunks"),
    ("tracklets", "female-obs"): ("fiddler_crab.tracklets.female_obs",
                                  "female pilot tracks as a gap-bridging observation table"),
    ("bridge", "female-link"): ("fiddler_crab.bridging.female_link",
                                "join female pilot tracks across 11-30 frame gaps"),
    ("analyze", "female-agreement"): ("fiddler_crab.analysis.female_agreement",
                                      "gap-bridging links on female tracklets vs the pilot's"),
    ("analyze", "durations"): ("fiddler_crab.analysis.durations",
                               "tracklet durations before and after gap bridging (figure)"),
    ("analyze", "track-figures"): ("fiddler_crab.analysis.track_figures",
                                   "male vs female tracks before and after bridging, from a crab run (figures)"),
    ("analyze", "correlations"): ("fiddler_crab.analysis.correlations",
                                  "male and female correlation functions, cross terms and ratios, with bands"),
    ("analyze", "correlation-figures"): ("fiddler_crab.analysis.correlation_figures",
                                         "figures of `crab analyze correlations` output"),
    ("review", "blind-sample"): ("fiddler_crab.review.blind_sample",
                                 "blind, stratified labelling strips of female tracks"),
    ("review", "identity-sheets"): ("fiddler_crab.review.identity_sheets",
                                    "sheets checking that a track keeps one crab across gaps"),
    ("review", "burrows"): ("fiddler_crab.review.burrow_alignment",
                            "burrow labels vs a video at several times (the pilot's own check)"),
    ("vlm", "call"): ("fiddler_crab.vlm.calls", "vision-model calls on blind strips (two calls each)"),
    ("vlm", "score"): ("fiddler_crab.vlm.agreement", "score vision-model calls against blind human labels"),
}


def run_passthrough(name: str, argv: List[str]) -> int:
    """Hand ``argv`` to the ``main`` of the module registered for ``name``."""
    assert name in PASSTHROUGH, name
    module = importlib.import_module(PASSTHROUGH[name])
    status = module.main(argv)
    assert isinstance(status, int), f"{PASSTHROUGH[name]}.main returned {status!r}"
    return status



def run_script(key: Tuple[str, str], argv: List[str]) -> int:
    """Run the module registered for ``key`` as ``__main__`` with ``argv``.

    Its own parser reads ``sys.argv``; a parse error or explicit exit raises
    SystemExit as it would from ``python -m``. ``sys.argv`` is restored after.
    """
    assert key in SCRIPTS, key
    saved = sys.argv
    # runpy puts the module's file in argv[0]; each script names its own prog.
    sys.argv = [SCRIPTS[key][0], *argv]
    try:
        runpy.run_module(SCRIPTS[key][0], run_name="__main__", alter_sys=True)
    finally:
        sys.argv = saved
    assert sys.argv is saved
    return 0

# ============================================================
# PARSER
# ============================================================


def build_parser() -> argparse.ArgumentParser:
    """Top-level parser with one subparser per command."""
    parser = argparse.ArgumentParser(prog="crab", description=__doc__.splitlines()[1] if __doc__ else None)
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # ----- verify -----
    p = sub.add_parser("verify", help="check pinned files against the receipt lockfile")
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument("--update", action="store_true", help="rewrite legacy/PINS.json from the receipts on disk")

    # ----- passthrough (parsed by the command's own module) -----
    p = sub.add_parser("bridge", add_help=False, help="gap bridging; `crab bridge -h` for its subcommands")
    p.add_argument("args", nargs=argparse.REMAINDER)
    p = sub.add_parser("run", add_help=False, help="run every stage of a run file; `crab run -h`")
    p.add_argument("args", nargs=argparse.REMAINDER)

    # ----- script groups (dispatched in main before argparse; listed for -h) -----
    groups: Dict[str, argparse._SubParsersAction] = {}
    for (group, name), (_, text) in SCRIPTS.items():
        if group in PASSTHROUGH:
            continue
        if group not in groups:
            g = sub.add_parser(group, help=f"{group} stage; `crab {group} -h` for its commands")
            groups[group] = g.add_subparsers(dest="script", required=True)
        groups[group].add_parser(name, add_help=False, help=text)

    expected = set(COMMANDS) | set(PASSTHROUGH) | {g for g, _ in SCRIPTS}
    assert set(sub.choices) == expected, "parser and command table disagree"
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """Entry point for the ``crab`` console script."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) >= 2 and (argv[0], argv[1]) in SCRIPTS:
        return run_script((argv[0], argv[1]), argv[2:])
    if argv and argv[0] in PASSTHROUGH:
        return run_passthrough(argv[0], argv[1:])
    args = build_parser().parse_args(argv)
    # A script group parses only without a known script name, so it never gets here.
    assert args.command in COMMANDS, args.command
    return COMMANDS[args.command](args)

# ============================================================
# __main__
# ============================================================


if __name__ == "__main__":

    sys.exit(main())
