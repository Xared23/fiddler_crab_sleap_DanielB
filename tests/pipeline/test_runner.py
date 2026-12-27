#!/usr/bin/env python3

"""
Tests for fiddler_crab.pipeline.runner and `crab run`, on committed inputs only.

- the female chain (female_obs -> female_bridge -> female_agreement) on the
  200-frame pilot fixture, with the real commands;
- the male chain on the 300-frame demo through `crab run` itself;
- skipping, re-running on a change, refusals and failures, with a recording
  stand-in for the commands where the real ones are not the point.

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import dataclasses
import json
import sys
from pathlib import Path
from typing import Dict, List

# ----- testing -----
import pytest
import yaml

# ----- local modules -----
from fiddler_crab import cli
from fiddler_crab.paths import PROJECT_ROOT
from fiddler_crab.pipeline import runner
from fiddler_crab.pipeline.config import parse_run
from fiddler_crab.pipeline.receipts import RECEIPT

# ============================================================
# CONSTANTS
# ============================================================

FIXTURE = "tests/fixtures/female_cam2_3_20400_20600"
FEMALE = {"run_id": "female_fixture", "cameras": {"Crab_Cam_2_3": {"frames": [20400, 20600],
                                                                     "female_pilot": FIXTURE}},
          "stages": {"female_obs": {}, "female_bridge": {}, "female_agreement": {}}}

# ============================================================
# HELPERS
# ============================================================


@pytest.fixture(autouse=True)
def fresh_stage_modules(monkeypatch: pytest.MonkeyPatch) -> None:
    """Forget stage modules other tests imported, so `crab run` executes them as a fresh process would."""
    names = [n for n in sys.modules if n.startswith(("fiddler_crab.tracklets.", "fiddler_crab.analysis.",
                                                       "fiddler_crab.bridging.cli", "fiddler_crab.vlm."))]
    for name in names:
        monkeypatch.delitem(sys.modules, name)
    assert not any(n.startswith("fiddler_crab.tracklets.") for n in sys.modules)


class Recorder:
    """Stands in for ``run_command``: records argv and writes a file into the command's --out."""

    def __init__(self, fail: str = "", tag: str = "") -> None:
        self.argv: List[List[str]] = []
        self.fail, self.tag = fail, tag

    def __call__(self, argv: List[str]) -> int:
        self.argv.append(argv)
        if self.fail and self.fail in argv:
            return 3
        out = PROJECT_ROOT / argv[argv.index("--out") + 1]
        folder = out if not out.suffix else out.parent
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "made.txt").write_text(" ".join(argv) + self.tag)
        return 0


def config(raw: Dict, root: Path):
    """``raw`` with its output root in ``root``."""
    return parse_run({**raw, "output_root": str(root / raw["run_id"])})


def statuses(outcomes: List[runner.Outcome]) -> Dict[str, str]:
    return {o.key: o.status for o in outcomes}

# ============================================================
# REAL COMMANDS
# ============================================================


def test_female_chain_runs_then_skips(tmp_path: Path) -> None:
    cfg = config(FEMALE, tmp_path)
    first = runner.run_plan(cfg)
    assert statuses(first) == {"Crab_Cam_2_3/female_pilot": "ran", "Crab_Cam_2_3/female_obs": "ran",
                               "Crab_Cam_2_3/female_bridge": "ran", "Crab_Cam_2_3/female_agreement": "ran"}
    cam = cfg.output_root / "Crab_Cam_2_3"
    agreement = json.loads((cam / "female_agreement/agreement.json").read_text())
    assert agreement["tracklets"] > 0 and "S1" in agreement
    receipt = json.loads((cam / "female_bridge" / RECEIPT).read_text())
    assert receipt["argv"][:2] == ["bridge", "run"] and "scorer=configs/tracking/link_scorer_v007.joblib" in receipt["inputs"]
    recorder = Recorder()
    again = runner.run_plan(cfg, command=recorder)
    assert set(statuses(again).values()) == {"done"} and not recorder.argv


def test_male_demo_through_crab_run(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    raw = yaml.safe_load((PROJECT_ROOT / "configs/pipeline/demo300_male_v001.yaml").read_text())
    raw["output_root"] = str(tmp_path / "male")
    (tmp_path / "run.yaml").write_text(yaml.safe_dump(raw))
    assert cli.main(["run", str(tmp_path / "run.yaml")]) == 0
    assert "Crab_Cam_2_2/male_bridge     ran" in capsys.readouterr().out
    complete = json.loads((tmp_path / "male/Crab_Cam_2_2/male_bridge/GAP_BRIDGING_COMPLETE.json").read_text())
    assert complete["counts"]["links"] > 0
    assert cli.main(["run", str(tmp_path / "run.yaml"), "--dry-run"]) == 0
    assert set(line.split()[1] for line in capsys.readouterr().out.strip().splitlines()) == {"done"}

# ============================================================
# SKIPPING AND RE-RUNNING
# ============================================================


def test_a_damaged_output_reruns_its_stage_and_new_bytes_rerun_the_stages_below(tmp_path: Path) -> None:
    cfg = config(FEMALE, tmp_path)
    first = Recorder()
    runner.run_plan(cfg, command=first)
    assert len(first.argv) == 3
    obs_out = cfg.output_root / "Crab_Cam_2_3/female_obs/made.txt"
    # rebuilt with the same bytes: the stages below keep their receipts
    obs_out.write_text("edited")
    second = Recorder()
    outcomes = runner.run_plan(cfg, command=second)
    assert statuses(outcomes)["Crab_Cam_2_3/female_obs"] == "ran" and len(second.argv) == 1
    assert statuses(outcomes)["Crab_Cam_2_3/female_agreement"] == "done"
    # rebuilt with different bytes: everything below runs again
    obs_out.write_text("edited again")
    third = Recorder(tag=" v2")
    runner.run_plan(cfg, command=third)
    assert [a[:2] for a in third.argv] == [["tracklets", "female-obs"], ["bridge", "run"],
                                           ["analyze", "female-agreement"]]
    fourth = Recorder()
    runner.run_plan(cfg, command=fourth)
    assert not fourth.argv


def test_a_changed_parameter_reruns_that_stage(tmp_path: Path) -> None:
    runner.run_plan(config(FEMALE, tmp_path), command=Recorder())
    hand = {**FEMALE, "stages": {**FEMALE["stages"], "female_bridge": {"config": "configs/tracking/gap_bridging_v001.yaml"}}}
    recorder = Recorder()
    outcomes = runner.run_plan(config(hand, tmp_path), command=recorder)
    assert statuses(outcomes)["Crab_Cam_2_3/female_obs"] == "done"
    assert [a[:2] for a in recorder.argv] == [["bridge", "run"], ["analyze", "female-agreement"]]


def test_only_limits_what_runs_but_keeps_current_receipts(tmp_path: Path) -> None:
    cfg = config(FEMALE, tmp_path)
    recorder = Recorder()
    outcomes = runner.run_plan(cfg, only=["female_obs"], command=recorder)
    assert statuses(outcomes) == {"Crab_Cam_2_3/female_pilot": "not selected", "Crab_Cam_2_3/female_obs": "blocked",
                                  "Crab_Cam_2_3/female_bridge": "not selected",
                                  "Crab_Cam_2_3/female_agreement": "not selected"}
    runner.run_plan(cfg, command=recorder)
    outcomes = runner.run_plan(cfg, only=["female_agreement"], command=recorder)
    assert set(statuses(outcomes).values()) == {"done"}

# ============================================================
# REFUSALS AND FAILURES
# ============================================================


def test_failure_stops_the_run(tmp_path: Path) -> None:
    outcomes = runner.run_plan(config(FEMALE, tmp_path), command=Recorder(fail="run"))
    assert [o.status for o in outcomes] == ["ran", "ran", "failed"]
    assert outcomes[-1].detail == "exit 3"


def test_dry_run_touches_nothing(tmp_path: Path) -> None:
    cfg = config(FEMALE, tmp_path)
    outcomes = runner.run_plan(cfg, dry_run=True, command=Recorder(fail="x"))
    assert [o.status for o in outcomes] == ["would run"] * 4 and not cfg.output_root.exists()


def test_output_root_must_belong_to_the_run(tmp_path: Path) -> None:
    foreign = tmp_path / "female_fixture"
    foreign.mkdir()
    (foreign / "precious.txt").write_text("keep")
    with pytest.raises(ValueError, match="not empty"):
        runner.run_plan(config(FEMALE, tmp_path), command=Recorder())
    (foreign / "precious.txt").unlink()
    runner.run_plan(config(FEMALE, tmp_path), command=Recorder())
    with pytest.raises(ValueError, match="belongs to run"):
        runner.run_plan(dataclasses.replace(config(FEMALE, tmp_path), run_id="other"), command=Recorder())
    with pytest.raises(ValueError, match="contains the project"):
        runner.claim_root(parse_run({**FEMALE, "output_root": str(PROJECT_ROOT.parent)}))


def test_missing_chunks_block_with_the_gpu_command(tmp_path: Path) -> None:
    raw = {"run_id": "needs_gpu", "cameras": {"Crab_Cam_2_3": {"frames": [0, 80], "video": "crab_vids/x.mp4"}},
           "stages": {"predict": {"span": 40}, "female_pilot": {}}}
    outcomes = runner.run_plan(config(raw, tmp_path), command=Recorder())
    assert [o.status for o in outcomes] == ["blocked"] * 3
    assert "SEX=female THRESHOLD=0.05" in outcomes[0].detail and "--array=0-1" in outcomes[0].detail
    assert "waits for" in outcomes[2].detail


def test_a_stage_that_raises_is_a_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(argv: List[str]) -> int:
        raise RuntimeError("broken stage")

    monkeypatch.setattr(cli, "main", boom)
    assert runner.run_command(["tracklets", "male"]) == 1
    monkeypatch.setattr(cli, "main", lambda argv: (_ for _ in ()).throw(SystemExit(4)))
    assert runner.run_command(["x"]) == 4
