#!/usr/bin/env python3

"""
Golden outputs of the female path on the committed 200-frame pilot slice.

``tests/fixtures/female_cam2_3_20400_20600`` is frames 20400-20600 of the
Crab_Cam_2_3 v008 pilot (``tools/make_female_fixture.py``). On it, each step
must reproduce what the pre-package scripts wrote (``scripts/female_gap_obs.py``,
``female_gap_bridge_eval.py`` and ``female_gap_link.py`` at origin/sam
15f300f, before phase 3b), digest for digest:

1. ``tracklets.female_obs``: the observation table and the tracklet table;
2. ``crab bridge run`` with the default config (S1 at p >= 0.5) on it;
3. ``analysis.female_agreement``: those links against the pilot's;
4. ``bridging.female_link``: the gate, links, chains, fill and hold-out (seed 0).

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import hashlib
import json
from pathlib import Path
from typing import Dict, Iterator, Tuple

# ----- numerics and tables -----
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# ----- testing -----
import pytest

# ----- local modules -----
from fiddler_crab.analysis import female_agreement
from fiddler_crab.bridging import cli as bridge_cli
from fiddler_crab.bridging import female_link
from fiddler_crab.io.schema import OBS_SCHEMA
from fiddler_crab.paths import PROJECT_ROOT
from fiddler_crab.tracklets import female_obs
from test_gap_bridging_pipeline import interpolated_digest, links_digest

# ============================================================
# CONSTANTS
# ============================================================

FIXTURE = PROJECT_ROOT / "tests/fixtures/female_cam2_3_20400_20600"
VIDEO, F0, F1 = "Crab_Cam_2_3", 20400, 20600
pytestmark = pytest.mark.golden

# Written by the pre-package scripts on the fixture (2026-12-27, pandas 2.3,
# pyarrow 22, scikit-learn 1.9.1); see the module docstring.
GOLDEN_OBS = {"rows": 30181, "accepted": 26359, "tracklets": 871, "pilot_tracks": 274,
              "sha256": "9168b49fe6b9cace06966e3311ca18ccea253627b34ebaa99791b6e13af8b7f1"}
GOLDEN_TRACKLETS_SHA256 = "b502495db7d7df5e7fa24127d39fc76335a9837c6013ac9b7c3dd705b46a369e"
GOLDEN_BRIDGE = {"links": 1517, "trajectories": 279,
                 "links_sha256": "15602d9f140e93ef37db76c3861908090a5039dd464cbe0a5acbe3a8a4e863dd",
                 "interpolated_sha256": "e116a01f5595a9e40e31df8ca21682947e7e00475c425c9ae3751c7dde8f5f67"}
GOLDEN_AGREEMENT_SHA256 = "fbbc1f1d24ed89ff388e380f747c910d8e86e142652a959231e2ab72346902b2"
GOLDEN_LINK_SHA256: Dict[str, str] = {
    "SUMMARY.json": "528c768aea2572b05283323c0513d71fb61f957b588e0b32d9f92174ac8a7e7c",
    "links.csv": "89db87806e43ed93b665206f708ae32aa851e0ee0c65c4128d28ec3bcfd16ce2",
    "chains.csv": "f33438a59d4cbab5e5cdd9a1553ae039febeceaa626049713d0583ea02ad9fd7",
    "holdout.csv": "d8c647c2c62f48a7f2e35bbcc01272f6e89904c1591ff5b9ac9a6019e81f7cd5",
    "holdout_pooled.csv": "f207d1cdb021149371cbf803362c7f5fdbc17b0ac9d22830ea260e18d4201cfd",
    "link_points.csv": "55c828e55088bf05cf272d38135f38cb7d94639149e4a082befcbd3a57c2ca2f"}

# ============================================================
# HELPERS
# ============================================================


def text_sha256(text: str) -> str:
    """Hex sha256 of UTF-8 text."""
    assert isinstance(text, str), type(text)
    return hashlib.sha256(text.encode()).hexdigest()


def frame_sha256(df: pd.DataFrame) -> str:
    """sha256 of a table's CSV text: every column, row order kept, floats as repr."""
    assert len(df.columns) > 0, "no columns"
    return text_sha256(df.to_csv(index=False))


def obs_digest(table: pa.Table) -> str:
    """Digest of an observation table, independent of the parquet writer version."""
    assert table.schema.equals(OBS_SCHEMA), table.schema
    return frame_sha256(table.to_pandas())


def folder_digests(folder: Path) -> Dict[str, str]:
    """sha256 of each female_link output.

    ``link_points`` is compared decompressed (gzip stamps the time), and
    SUMMARY.json without ``pilot``, the input path as given on the command line.
    """
    out = {name: text_sha256((folder / name).read_text())
           for name in GOLDEN_LINK_SHA256 if name not in ("link_points.csv", "SUMMARY.json")}
    summary = json.loads((folder / "SUMMARY.json").read_text())
    assert summary.pop("pilot"), "SUMMARY.json names its pilot folder"
    out["SUMMARY.json"] = text_sha256(json.dumps(summary, sort_keys=True))
    out["link_points.csv"] = frame_sha256(pd.read_csv(folder / "link_points.csv.gz"))
    return out

# ============================================================
# FIXTURES
# ============================================================


@pytest.fixture(scope="module")
def observations(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Tuple[Path, pd.DataFrame, Dict]]:
    """The fixture as an observation parquet, the tracklet table, and the INPUT counts."""
    out = tmp_path_factory.mktemp("female_obs")
    real, tracks = female_obs.load_window(FIXTURE, F0, F1)
    raw = female_obs.mark_tracked(female_obs.load_raw(FIXTURE, F0, F1), real)
    table = female_obs.observation_table(VIDEO, raw, real)
    pq.write_table(table, out / "observations.parquet", compression="zstd")
    tl = female_obs.tracklet_table(VIDEO, real, tracks)
    info = {"rows": table.num_rows, "accepted": int((raw["point"] >= 0).sum()),
            "tracklets": len(tl), "pilot_tracks": int(tl["track"].nunique()),
            "sha256": obs_digest(table)}
    assert (out / "observations.parquet").is_file()
    yield out / "observations.parquet", tl, info


@pytest.fixture(scope="module")
def bridged(observations, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """`crab bridge run` with the default config on the fixture's observations."""
    out = tmp_path_factory.mktemp("female_bridge") / "run"
    status = bridge_cli.main(["run", "--observations", str(observations[0]), "--out", str(out)])
    assert status == 0, status
    return out

# ============================================================
# TESTS
# ============================================================


def test_fixture_source_is_recorded() -> None:
    """The slice says where it came from; its window is the one tested here."""
    info = json.loads((FIXTURE / "SOURCE.json").read_text())
    assert info["frames"] == [F0, F1]
    files = {"tracks.csv", "track_points.csv.gz", *[f"predict_chunks/{s:06d}.npz" for s in range(F0, F1, 40)]}
    assert set(info["outputs"]) == files
    assert set(info["sources"]) == {f"{info['pilot']}/{f}" for f in files}


def test_female_obs_matches_the_script(observations) -> None:
    _, tl, info = observations
    assert info == GOLDEN_OBS
    assert frame_sha256(tl) == GOLDEN_TRACKLETS_SHA256


def test_default_bridge_on_females_matches(bridged: Path) -> None:
    links = pq.read_table(bridged / "links.parquet")
    traj = pq.read_table(bridged / "trajectories.parquet")
    obs = pq.read_table(bridged / "observations.parquet")
    got = {"links": links.num_rows, "trajectories": traj.num_rows,
           "links_sha256": links_digest(links), "interpolated_sha256": interpolated_digest(obs)}
    assert got == GOLDEN_BRIDGE


def test_agreement_with_pilot_matches(observations, bridged: Path) -> None:
    _, tl, _ = observations
    res = female_agreement.agreement(tl, female_agreement.load_links(bridged))
    res.update(female_agreement.trajectory_counts(bridged))
    assert text_sha256(json.dumps(res, sort_keys=True)) == GOLDEN_AGREEMENT_SHA256
    assert res["fill"]["pilot"] == res["fill"]["reproduced"] + res["fill"]["contradicted"] + res["fill"]["open"]


def test_female_link_matches_the_script(tmp_path: Path) -> None:
    out = tmp_path / "link"
    out.mkdir()
    summary = female_link.run(FIXTURE, out, [0], 40, 20, female_link.MARGIN, False, lambda s: None)
    assert summary["whole_video"]["links"] > 0
    assert folder_digests(out) == GOLDEN_LINK_SHA256
