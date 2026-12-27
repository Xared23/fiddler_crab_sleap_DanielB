#!/usr/bin/env python3

"""
The ``crab`` command: one entry point for every pipeline stage.

Subcommands so far::

    crab verify            # check pinned files against legacy/PINS.json
    crab verify --update   # rewrite the lockfile after adding receipts on purpose

Stage subcommands (predict, tracklets, bridge, vlm, analyze, run) are added
as their code moves into the package; see docs/ARCHITECTURE.md.

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import argparse
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional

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

    assert set(sub.choices) == set(COMMANDS), "parser and command table disagree"
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """Entry point for the ``crab`` console script."""
    args = build_parser().parse_args(argv)
    assert args.command in COMMANDS, args.command
    return COMMANDS[args.command](args)

# ============================================================
# __main__
# ============================================================


if __name__ == "__main__":

    sys.exit(main())
