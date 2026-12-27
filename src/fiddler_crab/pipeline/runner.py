#!/usr/bin/env python3

"""
Run the steps of a ``crab run`` plan in order, skipping every step whose receipt is current.

For each step, upstream first:

1. an upstream step that is not done blocks it;
2. its expected state (command, input digests, code hashes) is compared with
   its ``STAGE_COMPLETE.json``: a match means done, nothing runs;
3. otherwise its folder is cleared (only inside the run's ``output_root``,
   which carries ``RUN.json``), its ``crab`` command runs in this process, and
   a new receipt is written. A check step (no command) is done when its inputs
   exist, and blocked otherwise, with the command that makes them.

A failed command stops the run; later steps are not tried.

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import contextlib
import shutil
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

# ----- local modules -----
from fiddler_crab.io.receipts import atomic_json, load_json
from fiddler_crab.paths import PROJECT_ROOT
from fiddler_crab.pipeline import receipts as rc
from fiddler_crab.pipeline.config import RunConfig
from fiddler_crab.pipeline.stages import Step, input_digests, plan

# ============================================================
# CONSTANTS
# ============================================================

RUN_MARKER = "RUN.json"
STATUSES = ("done", "ran", "would run", "blocked", "failed", "not selected")
Command = Callable[[List[str]], int]

# ============================================================
# RESULTS
# ============================================================


@dataclass(frozen=True)
class Outcome:
    """What happened to one step."""

    key: str
    status: str
    detail: str = ""

    def __post_init__(self) -> None:
        assert self.status in STATUSES, self.status


def run_command(argv: List[str]) -> int:
    """Run ``crab <argv>`` in this process, from the project root (commands use project paths).

    A SystemExit becomes its exit code; any other exception is printed and
    counts as exit 1, so a failing stage stops the run with a status.
    """
    from fiddler_crab import cli

    try:
        with contextlib.chdir(PROJECT_ROOT):
            status = cli.main(list(argv))
    except SystemExit as stop:
        code = stop.code
        status = code if isinstance(code, int) else (0 if code is None else 1)
    except Exception:  # noqa: BLE001 - any stage failure is reported, not raised
        traceback.print_exc()
        status = 1
    assert isinstance(status, int), status
    return status

# ============================================================
# OUTPUT ROOT
# ============================================================


def claim_root(config: RunConfig) -> None:
    """Create the output root, or check that it belongs to this run (``RUN.json``)."""
    root = config.output_root
    if root == PROJECT_ROOT or PROJECT_ROOT.is_relative_to(root):
        raise ValueError(f"output_root {root} contains the project")
    marker = root / RUN_MARKER
    if marker.is_file():
        owner = load_json(marker, {})
        assert isinstance(owner, dict), marker
        if owner.get("run_id") != config.run_id:
            raise ValueError(f"{root} belongs to run {owner.get('run_id')!r}, not {config.run_id!r}")
        return
    if root.exists() and any(root.iterdir()):
        raise ValueError(f"{root} is not empty and has no {RUN_MARKER}; refusing to write a run there")
    root.mkdir(parents=True, exist_ok=True)
    atomic_json(marker, {"run_id": config.run_id,
                         "config": rc.display(config.source) if config.source else None})
    assert marker.is_file()


def clear(folder: Path, config: RunConfig) -> None:
    """Remove a stale step folder; only ever inside the run's claimed output root."""
    root = config.output_root
    assert (root / RUN_MARKER).is_file(), f"{root} is not a claimed run folder"
    assert folder.is_relative_to(root) and folder != root, f"{folder} is outside {root}"
    if folder.is_symlink() or folder.is_file():
        folder.unlink()
    elif folder.exists():
        shutil.rmtree(folder)
    assert not folder.exists()

# ============================================================
# STEPS
# ============================================================


def evaluate(step: Step, receipts: Dict[str, Dict[str, object]]) -> Dict[str, object]:
    """Expected receipt state of a step, from its upstream receipts and inputs as they are now."""
    inputs = input_digests(step)
    for need in step.needs:
        inputs[f"step:{need}"] = rc.upstream_digest(receipts[need])
    code = rc.code_digests(step.code, step.code_files)
    return rc.expected_state(list(step.argv or ()), inputs, code)


def run_step(step: Step, config: RunConfig, receipts: Dict[str, Dict[str, object]], dry_run: bool,
             command: Command) -> Outcome:
    """Bring one step up to date (see module docstring); records its receipt in ``receipts``."""
    missing = [n for n in step.needs if n not in receipts]
    if missing:
        return Outcome(step.key, "blocked", f"waits for {', '.join(missing)}")
    if step.blocked:
        return Outcome(step.key, "blocked", step.blocked)
    expected = evaluate(step, receipts)
    current = rc.read_receipt(step.directory)
    if rc.is_current(current, expected, step.directory):
        assert current is not None
        receipts[step.key] = current
        return Outcome(step.key, "done")
    if dry_run:
        return Outcome(step.key, "would run", "crab " + " ".join(step.argv) if step.argv else "check inputs")
    if step.argv is not None:
        # A check step's folder may hold the GPU chunks themselves: never clear it.
        clear(step.directory, config)
        step.directory.parent.mkdir(parents=True, exist_ok=True)
        print(f"[crab run] {step.key}: crab {' '.join(step.argv)}", flush=True)
        status = command(list(step.argv))
        if status != 0:
            return Outcome(step.key, "failed", f"exit {status}")
    header = {"stage": step.stage, "camera": step.camera, "run_id": config.run_id,
              "argv": list(step.argv or ())}
    receipts[step.key] = rc.write_receipt(step.directory, header, expected)
    return Outcome(step.key, "ran")


def run_plan(config: RunConfig, only: Optional[Sequence[str]] = None, dry_run: bool = False,
             command: Command = run_command) -> List[Outcome]:
    """Run the plan of ``config``; ``only`` limits which stages may run (upstream receipts still count).

    Parameters
    ----------
    config : RunConfig
        The parsed run file.
    only : sequence of str, optional
        Stage names allowed to run; the others are only checked for a current receipt.
    dry_run : bool
        Report what would run without touching the output root.
    command : Command
        Runs one ``crab`` command (tests pass a recorder).

    Returns
    -------
    List[Outcome]
        One per step, in plan order; stops after the first failure.
    """
    steps = plan(config)
    if not dry_run:
        claim_root(config)
    receipts: Dict[str, Dict[str, object]] = {}
    pending: List[str] = []                      # dry run: steps that would run
    outcomes: List[Outcome] = []
    for step in steps:
        waits = [n for n in step.needs if n in pending]
        if dry_run and waits and all(n in receipts or n in pending for n in step.needs):
            pending.append(step.key)
            outcomes.append(Outcome(step.key, "would run", f"after {', '.join(waits)}"))
            continue
        if only is not None and step.stage not in only:
            current = rc.read_receipt(step.directory)
            if current is not None and _still_current(step, current, receipts):
                receipts[step.key] = current
                outcomes.append(Outcome(step.key, "done"))
            else:
                outcomes.append(Outcome(step.key, "not selected"))
            continue
        outcome = run_step(step, config, receipts, dry_run, command)
        if outcome.status == "would run":
            pending.append(step.key)
        outcomes.append(outcome)
        if outcome.status == "failed":
            break
    assert len(outcomes) <= len(steps)
    return outcomes


def _still_current(step: Step, current: Dict[str, object], receipts: Dict[str, Dict[str, object]]) -> bool:
    """True when an unselected step's receipt still matches (so the steps below may use it)."""
    if any(n not in receipts for n in step.needs) or step.blocked:
        return False
    return rc.is_current(current, evaluate(step, receipts), step.directory)


def summary(outcomes: Sequence[Outcome]) -> str:
    """One line per step: key, status, detail."""
    width = max((len(o.key) for o in outcomes), default=0)
    lines = [f"{o.key:<{width}}  {o.status:<12} {o.detail}".rstrip() for o in outcomes]
    assert len(lines) == len(outcomes)
    return "\n".join(lines)
