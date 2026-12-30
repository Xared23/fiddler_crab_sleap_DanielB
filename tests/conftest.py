#!/usr/bin/env python3

"""
Shared pytest configuration: import paths, markers, Hypothesis profiles.

Markers (registered in pyproject.toml, enforced with --strict-markers):

- ``slow``: more than a few seconds; still runs in CI.
- ``data(*paths)``: needs project-relative files that a CI checkout does not
  have (videos, models, full predictions). Skipped when any path is missing,
  unless ``CRAB_REQUIRE_DATA=1``, which turns the skip into a failure (use it
  on Della so a missing input cannot pass silently).
- ``gpu``: needs CUDA. Skipped without a visible GPU, unless
  ``CRAB_REQUIRE_GPU=1``.

Environment gates applied here so that sha256-pinned test files, which
cannot be edited, still skip cleanly:

- test modules that import ``torch`` at module level are not collected when
  torch is absent (CI installs no GPU extra); the report header lists them;
- tests that decode H.264 with the system ``ffprobe`` skip where it cannot
  (Della login nodes ship an openh264-only FFmpeg; DEFECTS.md D-021).

Hypothesis profiles: ``dev`` (default) and ``ci`` (derandomized, no deadline,
selected with ``HYPOTHESIS_PROFILE=ci``). Per-test ``@settings`` still win.

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import functools
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List

# ----- testing -----
import pytest
from hypothesis import HealthCheck, settings

# ============================================================
# CONSTANTS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
# Script folders that tests import from by module name until their code moves
# into the fiddler_crab package (phase 3 of the 2026-12 reorganization).
IMPORT_DIRS = (ROOT / "scripts", ROOT / "tests", ROOT / "tools")

for _d in IMPORT_DIRS:
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

# Test modules that import torch (the ``train`` extra) at module level.
TORCH_MODULES = ("test_grace_prediction_tests.py", "test_milestone_checkpoints.py",
                 "test_training_workflow.py")
# Daniel's female v002 workflow tests (pinned) import torch, omegaconf and
# sleap_io at module level: they run only in the SLEAP environment.
SLEAP_MODULES = ("test_female_stage75.py", "test_female_workflow.py")
# Pinned tests (they cannot carry a ``data`` marker) that read untracked
# cluster data; they get the marker here, with the paths they need.
PINNED_DATA_TESTS = {
    "tests/test_female_regional_validation.py::RegionTests::test_real_accepted_puddle_tips_and_no_water_overlap":
        ("datasets/v007_best_body_first_dataframe_v001/config/water_regions.json",),
}
# Node ids that need an ffprobe able to decode H.264 (D-021).
FFPROBE_H264_TESTS = ("tests/test_crab_demo_chunks.py::ChunkTests::test_real_packet_copy_including_partial_final_gop",)

HAVE_TORCH = importlib.util.find_spec("torch") is not None
HAVE_SLEAP = all(importlib.util.find_spec(m) is not None
                 for m in ("torch", "omegaconf", "sleap_io"))
collect_ignore = ([] if HAVE_TORCH else list(TORCH_MODULES)) + \
    ([] if HAVE_SLEAP else list(SLEAP_MODULES))

settings.register_profile("dev", deadline=None)
settings.register_profile("ci", deadline=None, derandomize=True, print_blob=True,
                          suppress_health_check=[HealthCheck.too_slow])
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "dev"))

# ============================================================
# MARKER HANDLING
# ============================================================


def missing_paths(paths: List[str]) -> List[str]:
    """Project-relative paths among ``paths`` that do not exist."""
    assert all(isinstance(p, str) and not p.startswith("/") for p in paths), paths
    out = [p for p in paths if not (ROOT / p).exists()]
    assert len(out) <= len(paths)
    return out


def gpu_available() -> bool:
    """True if torch is importable and sees a CUDA device."""
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


@functools.lru_cache(maxsize=1)
def ffprobe_decodes_h264() -> bool:
    """True if the ffprobe that the code would call can decode a tiny H.264 clip."""
    probe = shutil.which("ffprobe") or "/usr/bin/ffprobe"
    try:
        import imageio_ffmpeg
    except ImportError:
        return False
    if not Path(probe).exists():
        return False
    with tempfile.TemporaryDirectory() as tmp:
        clip = Path(tmp) / "probe.mp4"
        enc = [imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-f", "lavfi", "-i",
               "testsrc=size=64x48:rate=30:duration=0.2", "-c:v", "libx264", "-crf", "0", str(clip)]
        if subprocess.run(enc, capture_output=True).returncode != 0:
            return False
        dec = [probe, "-v", "error", "-count_frames", "-show_entries", "stream=nb_read_frames", str(clip)]
        result = subprocess.run(dec, capture_output=True, text=True)
    assert isinstance(result.returncode, int)
    return result.returncode == 0 and not result.stderr.strip()


def pytest_report_header(config: pytest.Config) -> List[str]:
    """Say which modules were left out and why, so a skip is never silent."""
    assert config is not None
    if HAVE_TORCH:
        return ["torch present: all test modules collected"]
    return [f"torch absent (no train extra): not collected: {', '.join(TORCH_MODULES)}"]


def pytest_collection_modifyitems(config: pytest.Config, items: List[pytest.Item]) -> None:
    """Skip ``data``/``gpu`` tests whose requirements are absent (or fail if required)."""
    assert config is not None
    require_data = os.environ.get("CRAB_REQUIRE_DATA") == "1"
    require_gpu = os.environ.get("CRAB_REQUIRE_GPU") == "1"
    have_gpu = None
    for item in items:
        if item.nodeid in PINNED_DATA_TESTS:
            item.add_marker(pytest.mark.data(*PINNED_DATA_TESTS[item.nodeid]))
        mark = item.get_closest_marker("data")
        if mark is not None:
            missing = missing_paths(list(mark.args))
            if missing and not require_data:
                item.add_marker(pytest.mark.skip(reason=f"data not present: {', '.join(missing[:3])}"))
        if item.nodeid in FFPROBE_H264_TESTS and not ffprobe_decodes_h264():
            item.add_marker(pytest.mark.skip(reason="system ffprobe cannot decode H.264 (DEFECTS.md D-021)"))
        if item.get_closest_marker("gpu") is not None and not require_gpu:
            have_gpu = gpu_available() if have_gpu is None else have_gpu
            if not have_gpu:
                item.add_marker(pytest.mark.skip(reason="no CUDA GPU visible"))
