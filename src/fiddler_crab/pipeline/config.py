#!/usr/bin/env python3

"""
Run configuration for ``crab run``: one YAML file per run, read into frozen dataclasses.

A run names its cameras (video, frame window, image size, and any inputs made
elsewhere) and the stages to run with their parameters::

    run_id: v008_cam2_3_w20400_v001
    output_root: outputs/v008_cam2_3_w20400_v001     # git-ignored; absolute paths allowed
    cameras:
      Crab_Cam_2_3:
        video: crab_vids/Crab_Cam_2_3.mp4
        frames: [20400, 24000]                         # half-open window
        size: [7680, 4320]                             # width, height in pixels
        female_chunks: predictions/v008_cam2_3/female_t005   # optional: reuse these
        male_chunks: predictions/v008_cam2_3/male_t020
    stages:
      predict: {female_threshold: 0.05, male_threshold: 0.2, span: 3600}
      female_pilot: {ak_frames: [20928, 21600]}
      female_obs: {}
      female_bridge: {config: configs/tracking/gap_bridging_v007.yaml}
      female_agreement: {}

Relative paths are relative to the project root. A stage left out of
``stages`` does not run. The stage list and what each reads and writes are in
``fiddler_crab.pipeline.stages`` and docs/ARCHITECTURE.md.

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

# ----- local modules -----
from fiddler_crab.paths import PROJECT_ROOT

# ============================================================
# CONSTANTS
# ============================================================

RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")
CAMERA_KEYS = frozenset({"video", "frames", "size", "female_chunks", "male_chunks", "female_pilot",
                         "male_predictions", "water_regions"})
STAGE_NAMES = ("predict", "female_pilot", "female_obs", "female_bridge", "female_agreement",
               "male_tracklets", "male_bridge", "vlm_calls", "vlm_score")
RUN_WIDE_STAGES = ("vlm_calls", "vlm_score")
TOP_KEYS = frozenset({"run_id", "output_root", "cameras", "stages"})

# ============================================================
# DATACLASSES
# ============================================================


@dataclass(frozen=True)
class Camera:
    """One video of a run and the inputs made for it outside this run."""

    video_id: str
    frames: Tuple[int, int]
    size: Optional[Tuple[int, int]] = None
    video: Optional[Path] = None
    female_chunks: Optional[Path] = None
    male_chunks: Optional[Path] = None
    female_pilot: Optional[Path] = None
    male_predictions: Optional[Path] = None
    water_regions: Optional[Path] = None


@dataclass(frozen=True)
class RunConfig:
    """A parsed run file: id, output folder, cameras and per-stage parameters."""

    run_id: str
    output_root: Path
    cameras: Tuple[Camera, ...]
    stages: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    source: Optional[Path] = None

    def camera(self, video_id: str) -> Camera:
        """The camera named ``video_id``."""
        found = [c for c in self.cameras if c.video_id == video_id]
        assert len(found) == 1, f"no camera {video_id!r} in run {self.run_id}"
        return found[0]

# ============================================================
# PARSING
# ============================================================


def project_path(value: object) -> Path:
    """A config path: absolute as given, else relative to the project root."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"expected a path string, got {value!r}")
    path = Path(value)
    resolved = path if path.is_absolute() else PROJECT_ROOT / path
    assert resolved.is_absolute(), resolved
    return resolved


def _pair(value: object, what: str) -> Tuple[int, int]:
    """Two integers, as ``frames`` or ``size`` take them."""
    if not (isinstance(value, (list, tuple)) and len(value) == 2
            and all(isinstance(v, int) and not isinstance(v, bool) for v in value)):
        raise ValueError(f"{what} must be two integers, got {value!r}")
    return int(value[0]), int(value[1])


def parse_camera(video_id: str, raw: object) -> Camera:
    """One ``cameras`` entry; unknown keys, bad windows and bad sizes are refused."""
    if not isinstance(raw, dict):
        raise ValueError(f"camera {video_id}: expected a mapping, got {raw!r}")
    unknown = set(raw) - CAMERA_KEYS
    if unknown:
        raise ValueError(f"camera {video_id}: unknown keys {sorted(unknown)}")
    if not RUN_ID.match(video_id):
        raise ValueError(f"camera id {video_id!r} is not a plain name")
    start, stop = _pair(raw.get("frames"), f"camera {video_id}: frames")
    if not 0 <= start < stop:
        raise ValueError(f"camera {video_id}: frames [{start}, {stop}) is empty or negative")
    size = _pair(raw["size"], f"camera {video_id}: size") if "size" in raw else None
    if size is not None and min(size) <= 0:
        raise ValueError(f"camera {video_id}: size {size} must be positive")
    paths = {k: project_path(raw[k]) for k in CAMERA_KEYS - {"frames", "size"} if raw.get(k) is not None}
    camera = Camera(video_id=video_id, frames=(start, stop), size=size, **paths)
    assert camera.frames[0] < camera.frames[1]
    return camera


def parse_run(raw: object, source: Optional[Path] = None) -> RunConfig:
    """A whole run file, as loaded from YAML.

    Raises
    ------
    ValueError
        On an unknown top-level key or stage, a bad run id, no cameras, or a
        stage whose parameters are not a mapping.
    """
    if not isinstance(raw, dict):
        raise ValueError(f"a run file must be a mapping, got {type(raw).__name__}")
    unknown = set(raw) - TOP_KEYS
    if unknown:
        raise ValueError(f"unknown top-level keys {sorted(unknown)}")
    run_id = raw.get("run_id")
    if not isinstance(run_id, str) or not RUN_ID.match(run_id):
        raise ValueError(f"run_id {run_id!r} must be a plain name (letters, digits, . _ -)")
    cameras = raw.get("cameras") or {}
    stages = raw.get("stages") or {}
    if not isinstance(cameras, dict) or not isinstance(stages, dict):
        raise ValueError("cameras and stages must be mappings")
    bad = set(stages) - set(STAGE_NAMES)
    if bad:
        raise ValueError(f"unknown stages {sorted(bad)}; known: {', '.join(STAGE_NAMES)}")
    if not cameras and set(stages) - set(RUN_WIDE_STAGES):
        raise ValueError("per-camera stages need at least one camera")
    params: Dict[str, Dict[str, Any]] = {}
    for name, value in stages.items():
        if value is not None and not isinstance(value, dict):
            raise ValueError(f"stage {name}: parameters must be a mapping, got {value!r}")
        params[name] = dict(value or {})
    config = RunConfig(run_id=run_id, output_root=project_path(raw.get("output_root", f"outputs/{run_id}")),
                       cameras=tuple(parse_camera(str(k), v) for k, v in cameras.items()),
                       stages=params, source=source)
    assert config.output_root != PROJECT_ROOT, "output_root must not be the project root"
    return config


def load_run(path: Path) -> RunConfig:
    """Read and parse a run YAML file."""
    import yaml

    assert path.is_file(), f"no run file {path}"
    return parse_run(yaml.safe_load(path.read_text()), source=path.resolve())
