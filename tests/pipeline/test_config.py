#!/usr/bin/env python3

"""
Tests for fiddler_crab.pipeline.config (run files) and the committed configs/pipeline/*.yaml.

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import copy
from pathlib import Path
from typing import Dict

# ----- testing -----
import pytest
from hypothesis import example, given
from hypothesis import strategies as st

# ----- local modules -----
from fiddler_crab.paths import PROJECT_ROOT
from fiddler_crab.pipeline.config import STAGE_NAMES, load_run, parse_run, project_path
from fiddler_crab.pipeline.stages import plan

# ============================================================
# CONSTANTS
# ============================================================

RUN: Dict = {"run_id": "r1", "output_root": "/tmp/r1",
             "cameras": {"Cam_A": {"frames": [0, 300], "size": [100, 50], "video": "crab_vids/a.mp4"}},
             "stages": {"male_tracklets": {}, "male_bridge": None}}


def changed(**edits: object) -> Dict:
    """A copy of RUN with top-level keys replaced (None deletes)."""
    raw = copy.deepcopy(RUN)
    for k, v in edits.items():
        if v is None:
            raw.pop(k)
        else:
            raw[k] = v
    return raw

# ============================================================
# TESTS
# ============================================================


def test_parse_run_reads_cameras_paths_and_stages() -> None:
    config = parse_run(RUN)
    cam = config.camera("Cam_A")
    assert (cam.frames, cam.size, cam.video) == ((0, 300), (100, 50), PROJECT_ROOT / "crab_vids/a.mp4")
    assert config.output_root == Path("/tmp/r1") and config.stages == {"male_tracklets": {}, "male_bridge": {}}
    assert parse_run(changed(output_root=None)).output_root == PROJECT_ROOT / "outputs/r1"
    with pytest.raises(AssertionError, match="no camera"):
        config.camera("Cam_B")


@pytest.mark.parametrize("raw, match", [
    (changed(extra=1), "unknown top-level"),
    (changed(stages={"predict_all": {}}), "unknown stages"),
    (changed(stages={"male_bridge": [1]}), "must be a mapping"),
    (changed(cameras={"Cam_A": {"frames": [5, 5]}}), "empty"),
    (changed(cameras={"Cam_A": {"frames": [0, 1], "fps": 30}}), "unknown keys"),
    (changed(cameras={"Cam_A": {"frames": [0, 1], "size": [0, 5]}}), "positive"),
    (changed(cameras={"Cam_A": {"frames": [0.5, 1]}}), "two integers"),
    (changed(cameras={"../x": {"frames": [0, 1]}}), "plain name"),
    (changed(cameras={"Cam_A": {"frames": [0, 1], "video": ""}}), "path string"),
    (changed(cameras={}), "need at least one camera"),
    (["not", "a", "mapping"], "must be a mapping"),
])
def test_parse_run_refuses_bad_files(raw: object, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        parse_run(raw)


@given(run_id=st.text(min_size=1, max_size=30))
@example(run_id="a/b")
@example(run_id="v008_cam2_3.w-1")
def test_run_ids_are_plain_names(run_id: str) -> None:
    plain = run_id[0].isascii() and run_id[0].isalnum() and all(c.isascii() and (c.isalnum() or c in "._-")
                                                                 for c in run_id)
    if plain:
        assert parse_run(changed(run_id=run_id)).run_id == run_id
    else:
        with pytest.raises(ValueError, match="run_id"):
            parse_run(changed(run_id=run_id))


def test_run_wide_stages_need_no_camera() -> None:
    config = parse_run({"run_id": "v", "stages": {"vlm_calls": {}}})
    assert config.cameras == () and [s.key for s in plan(config)] == ["_run/vlm_calls"]


def test_project_path_keeps_absolute_paths() -> None:
    assert project_path("/abs/x") == Path("/abs/x") and project_path("x/y") == PROJECT_ROOT / "x/y"


@pytest.mark.parametrize("path", sorted((PROJECT_ROOT / "configs/pipeline").glob("*.yaml")), ids=lambda p: p.stem)
def test_committed_run_files_parse_and_plan(path: Path) -> None:
    config = load_run(path)
    assert config.run_id == path.stem and set(config.stages) <= set(STAGE_NAMES)
    assert config.output_root == PROJECT_ROOT / "outputs" / config.run_id
    steps = plan(config)
    assert steps and all(s.directory.is_relative_to(config.output_root) for s in steps)


def test_male_tracklets_read_v008_chunks_without_an_slp() -> None:
    raw = {"run_id": "v", "cameras": {"Cam_A": {"frames": [40, 120], "size": [100, 50],
                                                "male_chunks": "predictions/x/male_t020"}},
           "stages": {"male_tracklets": {}, "male_bridge": {}}}
    steps = {s.key: s for s in plan(parse_run(raw))}
    step = steps["Cam_A/male_tracklets"]
    assert step.argv is not None and step.argv[:2] == ("tracklets", "male-v008")
    assert step.argv[step.argv.index("--start") + 1] == "40" and step.needs == ("Cam_A/predict_male",)
    assert "Cam_A/predict_male" in steps and "tracklets/male_v008.py" in step.code
