#!/usr/bin/env python3

"""
Tests for fiddler_crab.tracklets.male (derive_tracks and `crab tracklets male`).

Runs on the committed 300-frame demo predictions (demo/crab_cam2_2_middle_300,
2 MB), so it needs no video, model or GPU.

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import json
import shutil
import sys
from pathlib import Path
from typing import Dict, Iterator, Tuple

# ----- numerics -----
import h5py
import numpy as np
import pyarrow.parquet as pq
import pytest
import yaml

# ----- local modules -----
from fiddler_crab import cli
from fiddler_crab.io.receipts import sha256
from fiddler_crab.paths import PROJECT_ROOT
from fiddler_crab.tracklets import male

# ============================================================
# CONSTANTS
# ============================================================

DEMO = PROJECT_ROOT / "demo/crab_cam2_2_middle_300"
RAW = DEMO / "Crab_Cam_2_2.frames_014250_014549.predictions.slp"
CONFIG: Dict = yaml.safe_load((PROJECT_ROOT / "configs/tracking/body_first_v001.yaml").read_text())
WIDTH, HEIGHT = 7680, 4320
WATER = [[0, 0], [4000, 0], [4000, 2500], [0, 2500]]

# ============================================================
# FIXTURES
# ============================================================


@pytest.fixture(scope="module")
def derived(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Tuple[Path, Dict]]:
    """``derive_tracks`` on the demo, with a water polygon, run once for the module."""
    out = tmp_path_factory.mktemp("male") / "tracklets"
    summary = male.derive_tracks(RAW, out, "Crab_Cam_2_2", dict(CONFIG), WIDTH, HEIGHT, WATER)
    yield out, summary

# ============================================================
# TESTS
# ============================================================


def test_summary_counts_and_hashes(derived: Tuple[Path, Dict]) -> None:
    out, summary = derived
    assert sorted(p.name for p in out.iterdir()) == ["Crab_Cam_2_2.tracked.slp", "TRACKLETS_COMPLETE.json",
                                                    "observations.parquet", "tracklets.parquet"]
    assert json.loads((out / "TRACKLETS_COMPLETE.json").read_text()) == summary
    # one row per raw instance in the demo file (as DEMO_COMPLETE.json records)
    assert summary["observations"] == 36573
    assert summary["accepted_for_tracking"] + summary["unassigned_observations"] == summary["observations"]
    assert summary["files"] == {name: sha256(out / name) for name in summary["files"]}


def test_observation_rows_match_the_slp(derived: Tuple[Path, Dict]) -> None:
    out, summary = derived
    obs = pq.read_table(out / "observations.parquet").to_pandas()
    tracks = pq.read_table(out / "tracklets.parquet").to_pandas()
    assert len(obs) == summary["observations"] and len(tracks) == summary["tracklets"]
    assert (obs["raw_instance_id"].values == np.arange(len(obs))).all()
    assigned = obs["tracklet_local_id"].notna()
    assert (assigned == obs["accepted_for_tracking"]).all()
    assert obs.loc[~assigned, "rejection_reason"].notna().all()
    # the tracked SLP's track field is the tracklet id minus one, -1 when unassigned
    with h5py.File(out / "Crab_Cam_2_2.tracked.slp", "r") as f:
        track = f["instances"]["track"][:]
        assert f.attrs["raw_predictions_sha256"] == sha256(RAW)
    np.testing.assert_array_equal(track, obs["tracklet_local_id"].fillna(0).astype(int).values - 1)
    assert int(tracks["length"].sum()) == summary["accepted_for_tracking"]


def test_water_column_follows_the_polygon(derived: Tuple[Path, Dict]) -> None:
    out, _ = derived
    obs = pq.read_table(out / "observations.parquet", columns=["body_x", "body_y", "water"]).to_pandas()
    known = obs["water"].notna()
    assert known.any()
    inside = (obs["body_x"] <= 4000) & (obs["body_y"] <= 2500)
    assert (obs.loc[known, "water"].astype(bool) == inside[known]).all()


def test_raw_file_is_untouched(derived: Tuple[Path, Dict]) -> None:
    demo = json.loads((DEMO / "DEMO_COMPLETE.json").read_text())
    assert sha256(RAW) == demo["artifacts"][RAW.name]["sha256"]
    assert derived[1]["raw_measurements_unchanged"] is True


def test_refuses_an_existing_folder(tmp_path: Path) -> None:
    with pytest.raises(FileExistsError):
        male.derive_tracks(RAW, tmp_path, "Crab_Cam_2_2", dict(CONFIG), WIDTH, HEIGHT)


def test_check_raw_unchanged_catches_an_edited_point(derived: Tuple[Path, Dict], tmp_path: Path) -> None:
    out, summary = derived
    edited = tmp_path / "edited.slp"
    shutil.copyfile(out / "Crab_Cam_2_2.tracked.slp", edited)
    with h5py.File(edited, "r+") as f:
        points = f["pred_points"][:1]
        points["x"] += 1
        f["pred_points"][:1] = points
    with pytest.raises(AssertionError):
        male.check_raw_unchanged(RAW, edited, summary["tracklets"])


def test_cli_matches_the_function(derived: Tuple[Path, Dict], tmp_path: Path,
                                  monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    regions = tmp_path / "water.json"
    regions.write_text(json.dumps({"videos": {"Crab_Cam_2_2": {"polygon_xy": WATER}}}))
    out = tmp_path / "cli"
    monkeypatch.setattr(sys, "argv", ["crab"])
    # runpy warns when the module it runs as __main__ is already imported
    monkeypatch.delitem(sys.modules, "fiddler_crab.tracklets.male", raising=False)
    cli.main(["tracklets", "male", "--predictions", str(RAW), "--out", str(out), "--width", str(WIDTH),
              "--height", str(HEIGHT), "--water-regions", str(regions)])
    assert json.loads(capsys.readouterr().out) == derived[1]
    for name in derived[1]["files"]:
        assert (out / name).read_bytes() == (derived[0] / name).read_bytes()


def test_cli_dataset_id_names_the_tracklets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = tmp_path / "named"
    monkeypatch.setattr(sys, "argv", ["crab"])
    # runpy warns when the module it runs as __main__ is already imported
    monkeypatch.delitem(sys.modules, "fiddler_crab.tracklets.male", raising=False)
    cli.main(["tracklets", "male", "--predictions", str(RAW), "--out", str(out), "--width", str(WIDTH),
              "--height", str(HEIGHT), "--dataset-id", "run7"])
    ids = pq.read_table(out / "tracklets.parquet", columns=["tracklet_id"]).column(0).to_pylist()
    assert ids and all(i.startswith("run7/Crab_Cam_2_2/t") for i in ids)
    water = pq.read_table(out / "observations.parquet", columns=["water"]).column(0)
    assert water.null_count == len(water)
