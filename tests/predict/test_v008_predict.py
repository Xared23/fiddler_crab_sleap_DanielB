#!/usr/bin/env python3

"""
Tests for the predict stage of fiddler_crab.predict.v008 (`crab predict v008`).

torch and sleap-nn are replaced by stand-in modules, so the chunking, resume,
time-budget and manifest logic run without a GPU (or the ``train`` extra).
The stand-in Predictor returns the faked outputs of tests/predict/test_v008.py.

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import argparse
import json
import shutil
import sys
from fractions import Fraction
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Dict, List

# ----- numerics -----
import numpy as np
import pytest

# ----- testing -----
from test_v008 import fake_batch

# ----- local modules -----
from fiddler_crab import cli, paths
from fiddler_crab.paths import PROJECT_ROOT
from fiddler_crab.predict import v008 as r

# ============================================================
# FIXTURES
# ============================================================


@pytest.fixture
def fake_stack(monkeypatch: pytest.MonkeyPatch) -> List[Dict]:
    """Stand-in ``torch`` and ``sleap_nn`` modules; returns the list of predict calls."""
    calls: List[Dict] = []

    class Predictor:
        @classmethod
        def from_model_paths(cls, dirs: List[str], **kwargs: object) -> "Predictor":
            assert len(dirs) == 2 and kwargs["device"] == "cuda"
            return cls()

        def predict(self, video: str, frames: List[int], **kwargs: object) -> List:
            calls.append({"video": video, "frames": frames, **kwargs})
            n_nodes = 1 if "female" in video else 5
            valid = np.random.default_rng(frames[0]).random((len(frames), 3)) < 0.6
            return [fake_batch(frames, valid, n_nodes, frames[0])]

    torch = ModuleType("torch")
    torch.__version__ = "0.0-fake"
    torch.cuda = SimpleNamespace(is_available=lambda: True)  # type: ignore[attr-defined]
    sleap_nn = ModuleType("sleap_nn")
    sleap_nn.__version__ = "0.0-fake"
    predictor = ModuleType("sleap_nn.inference.predictor")
    predictor.Predictor = Predictor  # type: ignore[attr-defined]
    for name, module in [("torch", torch), ("sleap_nn", sleap_nn), ("sleap_nn.inference", ModuleType("x")),
                         ("sleap_nn.inference.predictor", predictor)]:
        monkeypatch.setitem(sys.modules, name, module)
    return calls


@pytest.fixture
def models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Fake checkpoints for both sexes, under a fake project root."""
    root = tmp_path / "project"
    for sex in r.NODES:
        for stage in ("centroid", "centered"):
            (root / "models/v008" / sex / stage).mkdir(parents=True)
            (root / "models/v008" / sex / stage / "best.ckpt").write_bytes(f"{sex}{stage}".encode())
    monkeypatch.setattr(r, "MODELS", root / "models/v008")
    return root


@pytest.fixture
def video(tmp_path: Path) -> Path:
    """A 90-frame 16 x 16 MPEG-4 file (only its frame count is read)."""
    import av

    path = tmp_path / "female_clip.mp4"
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=Fraction(30000, 1001))
        stream.width, stream.height, stream.pix_fmt = 16, 16, "yuv420p"
        for i in range(90):
            frame = av.VideoFrame.from_ndarray(np.full((16, 16, 3), i, np.uint8), format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return path


def namespace(video: Path, out: Path, start: int = 0, stop: int = 90, sex: str = "female",
              budget_s: float = float("inf"), threshold: float = 0.05) -> argparse.Namespace:
    """``crab predict v008`` arguments."""
    return argparse.Namespace(sex=sex, video=video, start=start, stop=stop, threshold=threshold, out=out,
                              budget_s=budget_s)

# ============================================================
# TESTS
# ============================================================


def test_predict_writes_every_chunk_and_resumes(fake_stack: List[Dict], models: Path, video: Path,
                                                tmp_path: Path) -> None:
    out = tmp_path / "chunks"
    assert r.predict(namespace(video, out)) == 0
    assert sorted(p.name for p in out.glob("*.npz")) == ["000000.npz", "000040.npz", "000080.npz"]
    assert [c["frames"][0] for c in fake_stack] == [0, 40, 80] and fake_stack[-1]["frames"][-1] == 89
    assert all(c["peak_threshold"] == 0.05 and c["max_instances"] is None for c in fake_stack)
    arr = r.load_chunks(out, 0, 90)
    assert len(arr["frame"]) > 0 and arr["kp"].shape[1:] == (1, 2)
    manifest = json.loads((out / "RUN_MANIFEST_000000.json").read_text())
    assert manifest["script"] == "src/fiddler_crab/predict/v008.py"
    assert set(manifest["models"]) == {str(models / "models/v008/female" / s) for s in ("centroid", "centered")}
    # a rerun redoes only the chunk that is missing
    (out / "000040.npz").unlink()
    assert r.predict(namespace(video, out)) == 0
    assert [c["frames"][0] for c in fake_stack] == [0, 40, 80, 40]


def test_predict_stops_at_the_time_budget(fake_stack: List[Dict], models: Path, video: Path,
                                          tmp_path: Path) -> None:
    assert r.predict(namespace(video, tmp_path / "chunks", budget_s=-1.0)) == r.EXIT_REQUEUE
    assert not fake_stack and not list((tmp_path / "chunks").glob("*.npz"))


def test_predict_refuses_without_cuda(fake_stack: List[Dict], models: Path, video: Path, tmp_path: Path) -> None:
    sys.modules["torch"].cuda = SimpleNamespace(is_available=lambda: False)  # type: ignore[attr-defined]
    with pytest.raises(AssertionError, match="no CUDA GPU"):
        r.predict(namespace(video, tmp_path / "chunks"))
    assert not (tmp_path / "chunks").exists()


def test_manifest_refuses_a_different_run(fake_stack: List[Dict], models: Path, video: Path,
                                          tmp_path: Path) -> None:
    out = tmp_path / "chunks"
    out.mkdir()
    r.write_manifest(out, namespace(video, out))
    first = (out / "RUN_MANIFEST_000000.json").read_bytes()
    r.write_manifest(out, namespace(video, out))
    assert (out / "RUN_MANIFEST_000000.json").read_bytes() == first
    with pytest.raises(AssertionError, match="different run"):
        r.write_manifest(out, namespace(video, out, threshold=0.2))


def test_cli_runs_one_window(fake_stack: List[Dict], models: Path, video: Path, tmp_path: Path,
                             monkeypatch: pytest.MonkeyPatch) -> None:
    # the command recomputes MODELS from the project root when it runs
    monkeypatch.setattr(paths, "PROJECT_ROOT", models)
    monkeypatch.delitem(sys.modules, "fiddler_crab.predict.v008", raising=False)
    monkeypatch.setattr(sys, "argv", ["crab"])
    out = tmp_path / "cli"
    with pytest.raises(SystemExit) as stop:
        cli.main(["predict", "v008", "--sex", "female", "--video", str(video), "--start", "30", "--stop", "90",
                  "--threshold", "0.05", "--out", str(out)])
    assert stop.value.code == 0
    assert sorted(p.name for p in out.glob("*.npz")) == ["000030.npz", "000070.npz"]
    with pytest.raises(AssertionError, match="not a keyframe"):
        cli.main(["predict", "v008", "--sex", "male", "--video", str(video), "--start", "40", "--stop", "90",
                  "--threshold", "0.2", "--out", str(out)])


@pytest.mark.data("models/v008/female/centroid/best.ckpt", "models/v008/female/centered/best.ckpt",
                  "predictions/v008_cam2_3/female_t005/RUN_MANIFEST_000000.json")
def test_runner_manifests_still_resume(tmp_path: Path) -> None:
    """A chunk folder written by the frozen v008 runner passes the package's resume check."""
    pytest.importorskip("torch")
    pytest.importorskip("sleap_nn")
    source = PROJECT_ROOT / "predictions/v008_cam2_3/female_t005/RUN_MANIFEST_000000.json"
    shutil.copyfile(source, tmp_path / source.name)
    old = json.loads(source.read_text())
    r.write_manifest(tmp_path, namespace(Path(old["video"]), tmp_path, old["start"], old["stop"],
                                         old["sex"], threshold=old["peak_threshold"]))
    assert (tmp_path / source.name).read_bytes() == source.read_bytes()
