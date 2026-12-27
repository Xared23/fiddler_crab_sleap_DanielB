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
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Iterator, List, Tuple

# ----- testing -----
import pytest
from hypothesis import assume, example, given, settings
from hypothesis import strategies as st

# ----- local modules -----
from fiddler_crab import __version__, cli
from fiddler_crab.paths import PROJECT_ROOT

# ============================================================
# FIXTURES
# ============================================================

ECHO = """import json, sys
from pathlib import Path
Path(__file__).with_suffix(".json").write_text(json.dumps(sys.argv[1:]))
if sys.argv[1:] == ["--fail"]:
    raise SystemExit(3)
"""


@pytest.fixture(scope="module")
def echo_script(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Tuple[Tuple[str, str], Path]]:
    """A throwaway script registered as `crab echo argv`; it records the argv it was given."""
    folder = tmp_path_factory.mktemp("echo")
    (folder / "_crab_echo_script.py").write_text(ECHO)
    key = ("echo", "argv")
    sys.path.insert(0, str(folder))
    cli.SCRIPTS[key] = ("_crab_echo_script", "test only")
    try:
        yield key, folder / "_crab_echo_script.json"
    finally:
        del cli.SCRIPTS[key]
        sys.path.remove(str(folder))
    assert key not in cli.SCRIPTS


def crab(*args: str) -> subprocess.CompletedProcess:
    """Run `python -m fiddler_crab ARGS` in a fresh process."""
    return subprocess.run([sys.executable, "-m", "fiddler_crab", *args],
                          capture_output=True, text=True, check=False, timeout=120)

# ============================================================
# TESTS
# ============================================================


def test_parser_lists_every_command() -> None:
    """`crab -h` names the native and the passthrough commands."""
    parser = cli.build_parser()
    text = parser.format_help()
    for name in [*cli.COMMANDS, *cli.PASSTHROUGH, *{g for g, _ in cli.SCRIPTS}]:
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


@pytest.mark.parametrize("key", sorted(cli.SCRIPTS))
def test_script_modules_exist_and_name_their_command(key: Tuple[str, str]) -> None:
    """Every registered script is importable and its parser's prog is the crab command."""
    spec = importlib.util.find_spec(cli.SCRIPTS[key][0])
    assert spec is not None and spec.origin is not None, key
    source = Path(spec.origin).read_text()
    assert f'prog="crab {key[0]} {key[1]}"' in source, key
    assert 'if __name__ == "__main__":' in source, key


@pytest.mark.parametrize("args", [("tracklets", "female-obs"), ("bridge", "female-link"),
                                  ("analyze", "female-agreement")])
def test_script_help_and_usage_error(args: Tuple[str, str]) -> None:
    """`-h` prints the script's usage under its crab name; missing options exit 2."""
    shown = crab(*args, "-h")
    assert shown.returncode == 0, shown.stderr
    assert shown.stdout.startswith(f"usage: crab {' '.join(args)}")
    bad = crab(*args)
    assert bad.returncode == 2
    assert f"crab {' '.join(args)}: error: the following arguments are required" in bad.stderr


def test_group_without_script_is_a_usage_error(capsys: pytest.CaptureFixture) -> None:
    """`crab analyze` alone lists the analyze scripts and exits 2."""
    with pytest.raises(SystemExit) as stop:
        cli.main(["analyze"])
    assert stop.value.code == 2
    err = capsys.readouterr().err
    assert "durations" in err and "female-agreement" in err


def test_run_script_rejects_unknown_key() -> None:
    """Only registered scripts can be dispatched."""
    with pytest.raises(AssertionError):
        cli.run_script(("nosuch", "script"), [])


@settings(max_examples=25, deadline=None)
@given(argv=st.lists(st.text(alphabet=st.characters(blacklist_categories=("Cs",)), max_size=12),
                     max_size=5))
@example(argv=["--fail-not", "-h"])
def test_run_script_passes_argv_and_restores_it(echo_script, argv: List[str]) -> None:
    """The script sees exactly the arguments after its name; sys.argv is restored."""
    assume(argv != ["--fail"])              # the echo script's exit trigger
    key, record = echo_script
    before = list(sys.argv)
    assert cli.main([*key, *argv]) == 0
    assert json.loads(record.read_text()) == argv
    assert sys.argv == before


def test_run_script_exit_propagates_and_restores_argv(echo_script) -> None:
    """A script's SystemExit reaches the caller with its code; sys.argv is still restored."""
    key, _ = echo_script
    before = list(sys.argv)
    with pytest.raises(SystemExit) as stop:
        cli.main([*key, "--fail"])
    assert stop.value.code == 3
    assert sys.argv == before
