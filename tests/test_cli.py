#!/usr/bin/env python3

"""
Tests for the ``crab`` command-line dispatch (fiddler_crab.cli).

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import subprocess
import sys

# ----- testing -----
import pytest

# ----- local modules -----
from fiddler_crab import __version__, cli
from fiddler_crab.paths import PROJECT_ROOT

# ============================================================
# TESTS
# ============================================================


def test_parser_lists_every_command() -> None:
    """`crab -h` names the native and the passthrough commands."""
    parser = cli.build_parser()
    text = parser.format_help()
    for name in [*cli.COMMANDS, *cli.PASSTHROUGH]:
        assert name in text, name


def test_bridge_help_is_the_bridging_parser(capsys: pytest.CaptureFixture) -> None:
    """`crab bridge -h` reaches the bridging parser, under the prog name `crab bridge`."""
    with pytest.raises(SystemExit) as stop:
        cli.main(["bridge", "-h"])
    assert stop.value.code == 0
    out = capsys.readouterr().out
    assert out.startswith("usage: crab bridge")
    for sub in ("run", "fit", "sweep", "pool", "export", "train", "compare", "audit"):
        assert sub in out, sub


def test_bridge_arguments_pass_through(capsys: pytest.CaptureFixture) -> None:
    """Options after `bridge` go to the bridging parser, not to `crab`."""
    with pytest.raises(SystemExit) as stop:
        cli.main(["bridge", "run", "--observations", "x.parquet"])
    assert stop.value.code == 2
    assert "crab bridge run: error: the following arguments are required: --out" in capsys.readouterr().err


def test_bridge_missing_input_is_exit_1(tmp_path, capsys: pytest.CaptureFixture) -> None:
    """A missing observation file is a clean error (exit 1), not a traceback."""
    status = cli.main(["bridge", "run", "--observations", str(tmp_path / "absent.parquet"),
                       "--out", str(tmp_path / "out"),
                       "--config", str(PROJECT_ROOT / "configs/tracking/gap_bridging_v001.yaml")])
    assert status == 1
    assert capsys.readouterr().err.startswith("crab bridge: error:")


def test_run_passthrough_rejects_unknown_name() -> None:
    """Only registered modules can be dispatched."""
    with pytest.raises(AssertionError):
        cli.run_passthrough("nosuch", [])


def test_module_entry_point_version() -> None:
    """`python -m fiddler_crab --version` prints the package version."""
    done = subprocess.run([sys.executable, "-m", "fiddler_crab", "--version"],
                          capture_output=True, text=True, check=False, timeout=60)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == f"crab {__version__}"
