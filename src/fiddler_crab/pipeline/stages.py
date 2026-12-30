#!/usr/bin/env python3

"""
The stages of ``crab run``: what each one runs, reads and needs, per camera.

Order (each stage reads the folders of the stages before it)::

    predict (GPU, Slurm) ─┬─> female_pilot -> female_obs -> female_bridge -> female_agreement
                          └─> (male chunks feed female_pilot's male-overlap flag)
    male .predictions.slp ──> male_tracklets -> male_bridge
    blind-sample strips   ──> vlm_calls -> vlm_score

Every stage but ``predict`` is one ``crab`` command, run in-process by
``fiddler_crab.pipeline.runner``. ``predict`` only checks that the v008 chunks
of the window exist: inference needs a GPU, so the runner prints the Slurm
array command for ``jobs/v008_pilot_predict.slurm`` instead. A camera can also
name inputs made elsewhere (``female_chunks``, ``male_chunks``,
``female_pilot``, ``male_predictions``); the stage that would make them is
then a check of those files.

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

# ----- local modules -----
from fiddler_crab.paths import PROJECT_ROOT
from fiddler_crab.pipeline.config import Camera, RunConfig, project_path
from fiddler_crab.pipeline.receipts import display, file_digest
from fiddler_crab.predict.v008 import CHUNK, chunk_starts

# ============================================================
# CONSTANTS
# ============================================================

RUN_WIDE = "_run"                                  # folder of stages that span all cameras
PILOT_SOURCE = PROJECT_ROOT / "checks/female_temporal_pilot_v002/source/pilot.py"
DEFAULT_BRIDGE = "configs/tracking/gap_bridging_v007.yaml"
DEFAULT_TRACKER = "configs/tracking/body_first_v001.yaml"
GPU_TEMPLATE = "jobs/v008_pilot_predict.slurm"

# ============================================================
# STEPS
# ============================================================


@dataclass(frozen=True)
class Step:
    """One stage for one camera (or for the whole run): a command and what it depends on.

    ``argv`` is the ``crab`` command (None: a check of inputs made elsewhere).
    ``needs`` are the keys of upstream steps; ``inputs`` maps a name to a file
    made outside the run; ``code`` lists package parts (paths below
    src/fiddler_crab) and ``code_files`` other code, whose hashes decide
    whether a receipt is current. ``blocked`` explains why the step cannot be
    made here (for example: missing GPU chunks), with the command that makes it.
    """

    stage: str
    camera: Optional[str]
    directory: Path
    argv: Optional[Tuple[str, ...]]
    needs: Tuple[str, ...] = ()
    inputs: Tuple[Tuple[str, Path], ...] = ()
    code: Tuple[str, ...] = ()
    code_files: Tuple[Path, ...] = ()
    blocked: Optional[str] = None

    @property
    def key(self) -> str:
        """``<camera or _run>/<stage>``: unique within a run."""
        return f"{self.camera or RUN_WIDE}/{self.stage}"


def step_dir(config: RunConfig, camera: Optional[str], stage: str) -> Path:
    """Folder of a stage's outputs and receipt."""
    folder = config.output_root / (camera or RUN_WIDE) / stage
    assert folder.is_relative_to(config.output_root), folder
    return folder


def _p(path: Path) -> str:
    """A path as it appears in a command (project-relative when inside the project)."""
    return display(path)

# ============================================================
# PREDICTION CHECK
# ============================================================


def predict_steps(config: RunConfig, cam: Camera) -> List[Step]:
    """One check per sex that the window's v008 chunks exist (made by the GPU template)."""
    params = config.stages.get("predict")
    if params is None and cam.female_chunks is None and cam.male_chunks is None:
        return []
    params = dict(params or {})
    start, stop = cam.frames
    steps = []
    for sex, chunks, default_thr in (("female", cam.female_chunks, 0.05), ("male", cam.male_chunks, 0.2)):
        stage = f"predict_{sex}"
        folder = chunks or step_dir(config, cam.video_id, stage)
        names = [f"{s:06d}.npz" for s in chunk_starts(start, stop)]
        missing = [n for n in names if not (folder / n).is_file()]
        inputs = tuple((f"chunk:{n}", folder / n) for n in names if n not in missing)
        blocked = None
        if missing:
            span = int(params.get("span", 3600))
            assert span % CHUNK == 0, f"predict span {span} must be a multiple of {CHUNK}"
            n_tasks = -(-(stop - start) // span)
            video = _p(cam.video) if cam.video else "<camera video>"
            blocked = (f"{len(missing)} of {len(names)} {sex} chunks missing in {_p(folder)}; on a GPU node run\n"
                       f"  mkdir -p logs/v008_pilot && SEX={sex} THRESHOLD={params.get(f'{sex}_threshold', default_thr)}"
                       f" VIDEO={video} START={start} STOP={stop} SPAN={span} OUT={_p(folder)}"
                       f" sbatch --array=0-{n_tasks - 1} {GPU_TEMPLATE}")
        steps.append(Step(stage, cam.video_id, step_dir(config, cam.video_id, stage), None,
                          inputs=inputs, code=("predict",), blocked=blocked))
    assert len(steps) == 2
    return steps

# ============================================================
# FEMALE CHAIN
# ============================================================


def female_steps(config: RunConfig, cam: Camera) -> List[Step]:
    """female_pilot -> female_obs -> female_bridge -> female_agreement, as configured."""
    s, cid = config.stages, cam.video_id
    start, stop = cam.frames
    steps: List[Step] = []
    pilot_dir = cam.female_pilot or step_dir(config, cid, "female_pilot")
    if "female_pilot" in s or cam.female_pilot is not None:
        if cam.female_pilot is not None:
            steps.append(Step("female_pilot", cid, step_dir(config, cid, "female_pilot"), None,
                              inputs=tuple((f"pilot:{n}", cam.female_pilot / n)
                                           for n in ("tracks.csv", "track_points.csv.gz"))))
        else:
            assert cam.video is not None, f"camera {cid}: female_pilot needs `video`"
            ak = [str(int(f)) for f in s["female_pilot"].get("ak_frames", [20928, 21600])]
            chunks = {sex: getattr(cam, f"{sex}_chunks") or step_dir(config, cid, f"predict_{sex}")
                      for sex in ("female", "male")}
            argv = ("tracklets", "female-pilot", "--video", _p(cam.video), "--start", str(start), "--stop", str(stop),
                    "--out", _p(pilot_dir), "--female-chunks", _p(chunks["female"]),
                    "--male-chunks", _p(chunks["male"]), "--ak-frames", *ak)
            steps.append(Step("female_pilot", cid, pilot_dir, argv, needs=(f"{cid}/predict_female", f"{cid}/predict_male"),
                              inputs=(("video", cam.video),), code=("tracklets/female_pilot.py", "predict"),
                              code_files=(PILOT_SOURCE,)))
    obs_dir, bridge_dir = step_dir(config, cid, "female_obs"), step_dir(config, cid, "female_bridge")
    if "female_obs" in s:
        steps.append(Step("female_obs", cid, obs_dir,
                          ("tracklets", "female-obs", "--pilot", _p(pilot_dir), "--video", cid,
                           "--frames", str(start), str(stop), "--out", _p(obs_dir)),
                          needs=(f"{cid}/female_pilot",), code=("tracklets/female_obs.py", "io")))
    if "female_bridge" in s:
        cfg = project_path(s["female_bridge"].get("config", DEFAULT_BRIDGE))
        steps.append(Step("female_bridge", cid, bridge_dir,
                          ("bridge", "run", "--observations", _p(obs_dir / "observations.parquet"),
                           "--out", _p(bridge_dir), "--config", _p(cfg)),
                          needs=(f"{cid}/female_obs",), inputs=_bridge_inputs(cfg), code=("bridging", "io")))
    if "female_agreement" in s:
        folder = step_dir(config, cid, "female_agreement")
        steps.append(Step("female_agreement", cid, folder,
                          ("analyze", "female-agreement", "--tracklets", _p(obs_dir / "tracklets.csv"),
                           "--run", "S1", _p(bridge_dir), "--out", _p(folder / "agreement.json")),
                          needs=(f"{cid}/female_obs", f"{cid}/female_bridge"),
                          code=("analysis/female_agreement.py",)))
    return steps


def _bridge_inputs(cfg: Path) -> Tuple[Tuple[str, Path], ...]:
    """The bridging YAML and, for a learned config, the scorer and manifest it names.

    ``scorer_path`` is relative to the YAML's own folder, as
    ``fiddler_crab.bridging.config`` reads it.
    """
    import yaml

    assert cfg.is_file(), f"no gap-bridging config {cfg}"
    inputs = [("bridge_config", cfg)]
    scorer = (yaml.safe_load(cfg.read_text()) or {}).get("scorer_path")
    if scorer:
        path = Path(scorer) if Path(scorer).is_absolute() else cfg.resolve().parent / scorer
        inputs += [("scorer", path), ("scorer_manifest", path.with_suffix(".json"))]
    return tuple(inputs)

# ============================================================
# MALE CHAIN
# ============================================================


def male_steps(config: RunConfig, cam: Camera) -> List[Step]:
    """male_tracklets -> male_bridge.

    Tracklets come from the camera's raw ``.predictions.slp`` (v007) when it
    names one, otherwise from the window's v008 male chunks.
    """
    s, cid = config.stages, cam.video_id
    steps: List[Step] = []
    tracks_dir = step_dir(config, cid, "male_tracklets")
    if "male_tracklets" in s:
        assert cam.size is not None, f"camera {cid}: male_tracklets needs `size`"
        tracker = project_path(s["male_tracklets"].get("config", DEFAULT_TRACKER))
        common = ["--out", _p(tracks_dir), "--width", str(cam.size[0]), "--height", str(cam.size[1]),
                  "--video-id", cid, "--config", _p(tracker), "--dataset-id", config.run_id]
        inputs: List[Tuple[str, Path]] = [("tracker_config", tracker)]
        needs: Tuple[str, ...] = ()
        if cam.male_predictions is not None:
            argv = ["tracklets", "male", "--predictions", _p(cam.male_predictions), *common]
            inputs.append(("predictions", cam.male_predictions))
            code: Tuple[str, ...] = ("tracklets/male.py", "tracklets/body_first.py", "io")
        else:
            chunks = cam.male_chunks or step_dir(config, cid, "predict_male")
            argv = ["tracklets", "male-v008", "--chunks", _p(chunks), "--start", str(cam.frames[0]),
                    "--stop", str(cam.frames[1]), *common]
            needs = (f"{cid}/predict_male",)
            code = ("tracklets/male_v008.py", "tracklets/male.py", "tracklets/body_first.py", "predict", "io")
        if cam.water_regions is not None:
            argv += ["--water-regions", _p(cam.water_regions)]
            inputs.append(("water_regions", cam.water_regions))
        steps.append(Step("male_tracklets", cid, tracks_dir, tuple(argv), needs=needs, inputs=tuple(inputs),
                          code=code))
    if "male_bridge" in s:
        cfg = project_path(s["male_bridge"].get("config", DEFAULT_BRIDGE))
        folder = step_dir(config, cid, "male_bridge")
        steps.append(Step("male_bridge", cid, folder,
                          ("bridge", "run", "--observations", _p(tracks_dir / "observations.parquet"),
                           "--out", _p(folder), "--config", _p(cfg)),
                          needs=(f"{cid}/male_tracklets",), inputs=_bridge_inputs(cfg), code=("bridging", "io")))
    return steps

# ============================================================
# VISION MODEL
# ============================================================


def vlm_steps(config: RunConfig) -> List[Step]:
    """vlm_calls -> vlm_score on a blind-sample folder (run-wide, not per camera)."""
    s = config.stages
    steps: List[Step] = []
    calls_dir, score_dir = step_dir(config, None, "vlm_calls"), step_dir(config, None, "vlm_score")
    sample = project_path(s.get("vlm_calls", s.get("vlm_score", {})).get("sample", "checks/female_blind_labels_v001"))
    if "vlm_calls" in s:
        p = s["vlm_calls"]
        steps.append(Step("vlm_calls", None, calls_dir,
                          ("vlm", "call", "--sample", _p(sample), "--model", str(p.get("model", "stub")),
                           "--repeats", str(int(p.get("repeats", 2))), "--out", _p(calls_dir)),
                          inputs=(("labels_csv", sample / "labels.csv"),), code=("vlm",)))
    if "vlm_score" in s:
        p = s["vlm_score"]
        labels = [project_path(x) for x in p.get("labels", [str(sample / "labels.csv")])]
        argv = ["vlm", "score", "--calls", _p(calls_dir / "vlm_calls.parquet"), "--key", _p(sample / "_key/KEY.csv"),
                "--bar", str(float(p.get("bar", 0.95))), "--out", _p(score_dir / "agreement.json")]
        for path in labels:
            argv += ["--labels", _p(path)]
        steps.append(Step("vlm_score", None, score_dir, tuple(argv), needs=(f"{RUN_WIDE}/vlm_calls",),
                          inputs=tuple((f"labels:{i}", path) for i, path in enumerate(labels))
                          + (("key", sample / "_key/KEY.csv"),), code=("vlm",)))
    return steps

# ============================================================
# PLAN
# ============================================================


BUILDERS: Tuple[Callable[[RunConfig, Camera], List[Step]], ...] = (predict_steps, female_steps, male_steps)


def plan(config: RunConfig) -> List[Step]:
    """Every configured step, upstream before downstream."""
    steps: List[Step] = []
    for build in BUILDERS:
        for cam in config.cameras:
            steps += build(config, cam)
    steps += vlm_steps(config)
    keys = [s.key for s in steps]
    assert len(set(keys)) == len(keys), f"duplicate steps {keys}"
    seen: Dict[str, int] = {}
    for i, step in enumerate(steps):
        seen[step.key] = i
        for need in step.needs:
            if need in seen:
                continue
            raise ValueError(f"{step.key} needs {need}, which this run does not configure")
    return steps


def input_digests(step: Step) -> Dict[str, str]:
    """Digests of a step's external inputs (``file_digest``); refuses a missing file."""
    out = {}
    for name, path in step.inputs:
        if not path.is_file():
            raise FileNotFoundError(f"{step.key}: input {name} missing: {path}")
        out[f"{name}={_p(path)}"] = file_digest(path)
    assert len(out) == len(step.inputs), "two inputs share a name"
    return out
