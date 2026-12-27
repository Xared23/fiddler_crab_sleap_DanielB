#!/usr/bin/env python3

"""
End-to-end gap bridging of body-first tracklets (WP-D).

``run`` reads a published observation table, links tracklets across
``1..max_gap`` missing frames (per video), chains the links into
trajectories, fills every bridged frame with a recovered rejected detection
or an interpolated pose (recovered and interpolated rows carry the bridge's
``gap_frames`` and ``fill_confidence``), extends each trajectory at its ends
with rejected detections (tail recovery, v003), flags spurious one-frame
identities (``trajectory_status``, v003; flag only), checks the global
invariants and writes ``observations.parquet``, ``trajectories.parquet``,
``links.parquet`` and the ``GAP_BRIDGING_COMPLETE.json`` marker. The input is
never modified.

Sam
10/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
from __future__ import annotations

from collections import Counter
import hashlib
import importlib.metadata as metadata
from pathlib import Path
import time

# ----- numerics -----
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

# ----- local modules -----
from fiddler_crab.bridging import candidates, chains, features, geometry, identity, recover, tables, tails
from fiddler_crab.bridging.config import BridgeConfig
from fiddler_crab.bridging.types import DECISIONS, Bridge, Endpoint
from fiddler_crab.io.receipts import sha256

# ============================================================
# CONSTANTS
# ============================================================

VERSIONED_PACKAGES = ('numpy', 'scipy', 'pyarrow', 'scikit-learn')

# ============================================================
# INPUT
# ============================================================


def _progress(stage: str, started: float, detail: str) -> None:
    """Print one progress line (flushed so Slurm logs stay current)."""
    print(f"[crab bridge] {time.monotonic() - started:7.1f}s {stage}: {detail}", flush=True)


def input_files(observations_path: Path) -> list[Path]:
    """Parquet files making up the observation input.

    Parameters
    ----------
    observations_path : Path
        A single parquet file, or a directory searched recursively for
        ``*.parquet`` (hidden files skipped), e.g. the published dataset's
        ``tables/observations/``.

    Returns
    -------
    list of Path
        Files in sorted path order.

    Raises
    ------
    FileNotFoundError
        If the path does not exist or a directory holds no parquet file.
    """
    path = Path(observations_path)
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(f"observations not found: {path}")
    files = sorted(p for p in path.rglob('*.parquet')
                   if not any(part.startswith('.') for part in p.relative_to(path).parts))
    if not files:
        raise FileNotFoundError(f"no parquet files under {path}")
    return files


def input_digest(observations_path: Path, files: list[Path]) -> tuple[str, list[dict] | None]:
    """SHA-256 of the input: the file hash, or for a directory the hash of its listing.

    Parameters
    ----------
    observations_path : Path
        Path passed to :func:`run`.
    files : list of Path
        Output of :func:`input_files`.

    Returns
    -------
    digest : str
        ``sha256(file)`` for a file input; for a directory, the SHA-256 of the
        lines ``"<relative path>\\t<file sha256>\\n"`` in sorted order.
    per_file : list of dict or None
        ``[{path, sha256}]`` for a directory input, else None.
    """
    root = Path(observations_path)
    if root.is_file():
        return sha256(root), None
    per_file = [{'path': str(f.relative_to(root)), 'sha256': sha256(f)} for f in files]
    listing = ''.join(f"{r['path']}\t{r['sha256']}\n" for r in per_file)
    return hashlib.sha256(listing.encode()).hexdigest(), per_file


def read_observations(files: list[Path]) -> pa.Table:
    """Read and concatenate the observation parquet files with pyarrow only."""
    parts = [pq.read_table(f) for f in files]
    if len(parts) == 1:
        return parts[0]
    schema = parts[0].schema
    for f, part in zip(files, parts):
        if not part.schema.equals(schema, check_metadata=False):
            raise ValueError(f"{f} has a different schema from {files[0]}")
    return pa.concat_tables(parts)


# ============================================================
# STAGES
# ============================================================


def link_videos(endpoints: dict[str, tuple[Endpoint, Endpoint]], videos: list[str],
                cfg: BridgeConfig,
                stats: dict[str, int] | None = None,
                scorer=None) -> tuple[list[tuple[str, str]], pa.Table]:
    """Run the candidate linker per video.

    Parameters
    ----------
    endpoints : dict
        ``tracklet_id -> (start, end)`` from :func:`geometry.endpoints`.
    videos : list of str
        Every video of the input (videos without tracklets yield no rows).
    cfg : BridgeConfig
        Linking parameters.
    stats : dict, optional
        Replaced in place by the totals over all videos of the linker's
        ``{'enumerated', 'pruned_by_radius'}`` pair counts.
    scorer : Scorer, optional
        Learned link scorer (v004), passed through to the linker when
        ``cfg.cost_model == 'learned'``; the linker resolves one from
        ``cfg.scorer_path`` when omitted.

    Returns
    -------
    links : list of (str, str)
        One-to-one links of all videos, video by video.
    links_table : pa.Table
        The audit table (:data:`tables.LINKS_SCHEMA`).
    """
    ends, starts = _endpoints_by_video(endpoints, videos)
    links: list[tuple[str, str]] = []
    parts = []
    totals = {'enumerated': 0, 'pruned_by_radius': 0}
    extra = {'scorer': scorer} if scorer is not None else {}
    for video in videos:
        video_stats: dict[str, int] = {}
        video_links, decisions = candidates.link_tracklets(ends[video], starts[video], cfg,
                                                           stats=video_stats, **extra)
        assert video_stats['enumerated'] == len(decisions), "one audit row per enumerated pair"
        for key in totals:
            totals[key] += int(video_stats[key])
        links.extend(video_links)
        parts.append(tables.links_table(decisions, video))
    if stats is not None:
        stats.clear()
        stats.update(totals)
    return links, tables.concat_links(parts)


def fill_bridges(trajectories: dict[str, list[str]],
                 endpoints: dict[str, tuple[Endpoint, Endpoint]],
                 cfg: BridgeConfig) -> list[Bridge]:
    """One filled bridge per consecutive member pair of every trajectory."""
    bridges: list[Bridge] = []
    for traj, members in trajectories.items():
        pairs = zip(members[:-1], members[1:])
        for (a, b), bridge_id in zip(pairs, chains.bridge_ids(traj, members)):
            end_a, start_b = endpoints[a][1], endpoints[b][0]
            bridges.append(geometry.fill_bridge(end_a, start_b, traj, bridge_id, cfg))
    return bridges


# ============================================================
# INVARIANTS
# ============================================================


def check_invariants(tracklet_ids: list[str], trajectories: dict[str, list[str]],
                     n_links: int, n_input_rows: int, observations: pa.Table,
                     trajectory_table: pa.Table) -> None:
    """Raise ``RuntimeError`` if the assembled outputs violate a global invariant.

    Checks: every tracklet is in exactly one trajectory; ``n_trajectories ==
    n_tracklets - n_links``; output rows == input rows + interpolated rows;
    every trajectory's frames are contiguous and unique (``end - start + 1 ==
    n_observed + n_recovered + n_interpolated + n_recovered_tail`` and no
    (trajectory_id, frame) appears twice); every ``recovered_tail`` row lies
    outside the span of its trajectory's other rows (the chained tracklets and
    their bridges) and inside the trajectory table's span; when present,
    ``trajectory_status`` is set on exactly the assigned rows and on every
    trajectory, and agrees between the two tables.
    """
    members = [m for ms in trajectories.values() for m in ms]
    if len(members) != len(set(members)) or set(members) != set(tracklet_ids):
        raise RuntimeError("tracklets are not partitioned into trajectories")
    if len(trajectories) != len(tracklet_ids) - n_links:
        raise RuntimeError(f"{len(trajectories)} trajectories != {len(tracklet_ids)} tracklets "
                           f"- {n_links} links")
    if trajectory_table.num_rows != len(trajectories):
        raise RuntimeError("trajectory table does not have one row per trajectory")
    n_interp = pc.sum(pc.equal(observations['source'], 'interpolated')).as_py() or 0
    if observations.num_rows != n_input_rows + n_interp:
        raise RuntimeError(f"{observations.num_rows} output rows != {n_input_rows} input rows "
                           f"+ {n_interp} interpolated")
    t = trajectory_table.to_pydict()
    span = np.asarray(t['end_frame'], np.int64) - np.asarray(t['start_frame'], np.int64) + 1
    filled = (np.asarray(t['n_observed'], np.int64) + np.asarray(t['n_recovered'], np.int64)
              + np.asarray(t['n_interpolated'], np.int64)
              + np.asarray(t['n_recovered_tail'], np.int64))
    bad = np.flatnonzero(span != filled)
    if bad.size:
        raise RuntimeError(f"{bad.size} trajectories are not contiguous, "
                           f"e.g. {t['trajectory_id'][bad[0]]}")
    assigned = observations.select(['trajectory_id', 'frame']).filter(
        pc.is_valid(observations['trajectory_id']))
    unique = assigned.group_by(['trajectory_id', 'frame']).aggregate([]).num_rows
    if unique != assigned.num_rows:
        raise RuntimeError(f"{assigned.num_rows - unique} duplicate (trajectory_id, frame) rows")

    is_tail = pc.fill_null(pc.equal(observations['source'], 'recovered_tail'), False)
    if pc.any(is_tail).as_py():
        tail = observations.select(['trajectory_id', 'frame']).filter(is_tail).to_pydict()
        core = observations.select(['trajectory_id', 'frame']).filter(
            pc.and_(pc.is_valid(observations['trajectory_id']), pc.invert(is_tail)))
        core = core.group_by('trajectory_id').aggregate([('frame', 'min'), ('frame', 'max')])
        core_span = dict(zip(core['trajectory_id'].to_pylist(),
                             zip(core['frame_min'].to_pylist(), core['frame_max'].to_pylist())))
        table_span = dict(zip(t['trajectory_id'], zip(t['start_frame'], t['end_frame'])))
        for traj, frame in zip(tail['trajectory_id'], tail['frame']):
            lo, hi = core_span[traj]
            if lo <= frame <= hi:
                raise RuntimeError(f"tail row of {traj} at frame {frame} lies inside its "
                                   f"tracklets' span {lo}..{hi}")
            start, end = table_span[traj]
            if not start <= frame <= end:
                raise RuntimeError(f"tail row of {traj} at frame {frame} lies outside the "
                                   f"trajectory span {start}..{end}")

    status_name = tables.STATUS_FIELD.name
    if status_name in observations.schema.names or status_name in trajectory_table.schema.names:
        if not (status_name in observations.schema.names
                and status_name in trajectory_table.schema.names):
            raise RuntimeError("trajectory_status is on one output table only")
        mismatch = pc.sum(pc.xor(pc.is_valid(observations['trajectory_id']),
                                 pc.is_valid(observations[status_name]))).as_py() or 0
        if mismatch or trajectory_table[status_name].null_count:
            raise RuntimeError("trajectory_status is not set on exactly the assigned rows")
        by_traj = dict(zip(t['trajectory_id'], t[status_name]))
        pairs = observations.select(['trajectory_id', status_name]).filter(
            pc.is_valid(observations['trajectory_id'])).group_by(
            ['trajectory_id', status_name]).aggregate([]).to_pydict()
        if (len(pairs['trajectory_id']) != len(by_traj)
                or any(by_traj.get(k) != v for k, v in zip(pairs['trajectory_id'],
                                                            pairs[status_name]))):
            raise RuntimeError("trajectory_status differs between observations and trajectories")


# ============================================================
# RUN
# ============================================================


def package_versions() -> dict[str, str]:
    """Installed versions of the numerical dependencies ('' when not installed)."""
    versions = {}
    for name in VERSIONED_PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = ''
    return versions


def _endpoints_by_video(endpoints: dict[str, tuple[Endpoint, Endpoint]], videos: list[str]
                        ) -> tuple[dict[str, list[Endpoint]], dict[str, list[Endpoint]]]:
    """Split ``tracklet_id -> (start, end)`` into per-video END and START lists."""
    ends: dict[str, list[Endpoint]] = {v: [] for v in videos}
    starts: dict[str, list[Endpoint]] = {v: [] for v in videos}
    for start, end in endpoints.values():
        starts[start.video_id].append(start)
        ends[end.video_id].append(end)
    return ends, starts


def pair_feature_export(endpoints: dict[str, tuple[Endpoint, Endpoint]], videos: list[str],
                        cfg: BridgeConfig) -> pa.Table:
    """``pair_features.parquet`` content (v004): one row per enumerated pair, video by video,
    in the order of the links audit table (:func:`features.pair_feature_table`)."""
    ends, starts = _endpoints_by_video(endpoints, videos)
    parts = [features.pair_feature_table(ends[v], starts[v], cfg, v) for v in videos]
    parts = [t for t in parts if t.num_rows]
    return pa.concat_tables(parts) if parts else features.PAIR_FEATURES_SCHEMA.empty_table()


def run(observations_path: Path, out_dir: Path, cfg: BridgeConfig, force: bool = False) -> dict:
    """Bridge short gaps between tracklets and write the output tables.

    Parameters
    ----------
    observations_path : Path
        Published observation parquet file, or a directory of parquet parts.
    out_dir : Path
        Output directory; refuses existing outputs unless ``force``.
    cfg : BridgeConfig
        Linking, recovery and fill parameters.
    force : bool
        Overwrite existing outputs. Without ``cfg.export_pair_features`` a
        ``pair_features.parquet`` left by an earlier exporting run is deleted
        (just before the write), so no stale, unlisted feature file survives.

    Returns
    -------
    dict
        Content of ``GAP_BRIDGING_COMPLETE.json``: ``config``, ``gate``
        (``gate_model`` and the active ``max_assignment_cost``,
        ``unmatched_cost`` and ``minimum_cost_margin`` on that model's cost
        scale), ``input``, ``counts`` (including ``candidate_pairs``:
        ``enumerated`` audit rows and ``pruned_by_radius`` pairs beyond the
        sqrt prefilter radius; ``n_recovered_tail`` tail detections;
        ``spurious_trajectories``; ``identity_starts`` and
        ``identity_starts_identity_only``, trajectories starting after their
        video's first frame, all and identities only; ``claw_side_suppressed``,
        audit rows that would have been claw-side vetoed but for an axis flip,
        reason suffix ``'; axis_flip'``), ``versions``, ``timings``
        (v004: wall seconds per stage, ``time.perf_counter``) and ``outputs``
        (sha256 and rows per file; with ``cfg.export_pair_features`` also
        ``pair_features.parquet``). ``gate`` also carries ``cost_model``,
        ``assignment`` and ``unmatched_cost_mode`` (v004). ``timings`` is
        wall-clock and the only block that differs between two runs of the
        same input and configuration.

    Raises
    ------
    FileExistsError
        If outputs exist and ``force`` is False (checked before any work).
    RuntimeError
        If an output invariant is violated; nothing is written then.
    FileNotFoundError, ValueError
        From the scorer loader when ``cfg.cost_model == 'learned'`` and the
        model at ``cfg.scorer_path`` is missing or incompatible (before any
        work).
    """
    started = time.monotonic()
    timings: dict[str, float] = {}
    clock = time.perf_counter()

    def lap(stage: str) -> None:
        nonlocal clock
        now = time.perf_counter()
        timings[stage] = now - clock
        clock = now

    out_dir = Path(out_dir)
    outputs = tables.OUTPUT_NAMES + ((features.PAIR_FEATURES_NAME,) if cfg.export_pair_features else ())
    existing = [n for n in outputs + (tables.COMPLETE_NAME,) if (out_dir / n).exists()]
    if existing and not force:
        raise FileExistsError(f"outputs already exist in {out_dir}: {existing}; use --force")
    scorer = None
    if cfg.cost_model == 'learned':
        from fiddler_crab.bridging import scorer as scorer_mod
        scorer = scorer_mod.resolve_scorer(cfg)

    files = input_files(observations_path)
    digest, per_file = input_digest(observations_path, files)
    obs = read_observations(files)
    videos = sorted(set(obs['video_id'].unique().to_pylist()) - {None})
    _progress('read', started,
              f"{obs.num_rows} rows, {len(videos)} videos from {len(files)} file(s)")
    lap('read')

    endpoints = geometry.endpoints(obs, cfg)
    tracklet_ids = sorted(endpoints)
    named = set(pc.unique(obs['tracklet_id'].drop_null()).to_pylist())
    if named != set(tracklet_ids):
        raise ValueError(f"{len(named ^ set(tracklet_ids))} tracklet ids have no accepted rows "
                         "or vice versa")
    _progress('endpoints', started, f"{len(tracklet_ids)} tracklets")
    lap('endpoints')

    pair_stats: dict[str, int] = {}
    links, links_table = link_videos(endpoints, videos, cfg, stats=pair_stats, scorer=scorer)
    decision_counts = Counter(links_table['decision'].to_pylist())
    _progress('link', started, f"{len(links)} links from {links_table.num_rows} candidate pairs "
              f"({pair_stats['pruned_by_radius']} beyond R_max not enumerated) "
              f"{dict(sorted(decision_counts.items()))}")
    lap('link')

    trajectories = chains.build_trajectories(tracklet_ids, links, endpoints)
    trajectory_of = chains.tracklet_to_trajectory(trajectories)
    _progress('chain', started, f"{len(trajectories)} trajectories")
    lap('chain')

    bridges = fill_bridges(trajectories, endpoints, cfg)
    recovered = recover.recover_detections(obs, bridges, cfg)
    bridge_of = recover.bridge_of_recovered(bridges, recovered)
    n_gap_frames = int(sum(len(b.frames) for b in bridges))
    _progress('fill', started, f"{len(bridges)} bridges over {n_gap_frames} frames, "
              f"{len(recovered)} recovered detections")
    lap('fill')

    tail_rows: dict = {}
    if cfg.tail_recovery:
        tail_rows = tails.recover_tails(
            obs, trajectories, endpoints, used=set(recovered.values()),
            radius_px=cfg.tail_radius_px, max_frames=cfg.tail_max_frames,
            reasons=cfg.tail_reasons, exclusion_px=cfg.tail_exclusion_px,
            horizon=cfg.prediction_horizon_frames)
    tail_bridge_of = tails.tail_bridge_of(tail_rows, trajectories, endpoints)
    tail_info = tails.tail_info(tail_rows, trajectories, endpoints, cfg)
    _progress('tails', started, f"{len(tail_rows)} tail detections on {len(tail_info)} tails"
              + ("" if cfg.tail_recovery else " (disabled)"))
    lap('tails')

    fps = cfg.fps if 'time_s' in obs.schema.names else None
    pairs = [(b, geometry.synthetic_rows(b, obs.schema, fps=fps)) for b in bridges]
    synthetic = tables.synthetic_table(pairs, obs.schema, recovered, cfg)
    observations = tables.assemble_observations(obs, trajectory_of, recovered, bridge_of, synthetic,
                                                tables.bridge_info_table(bridges, cfg),
                                                tails=tail_rows, tail_bridge_of=tail_bridge_of,
                                                tail_info=tail_info)
    trajectory_table = tables.trajectory_table(observations, trajectories)
    status = identity.classify_trajectories(observations, min_frames=cfg.min_identity_frames,
                                            min_score=cfg.min_identity_score)
    starts = identity.identity_starts(trajectory_table, observations, status)
    observations, trajectory_table = tables.append_status(observations, trajectory_table, status)
    check_invariants(tracklet_ids, trajectories, len(links), obs.num_rows, observations,
                     trajectory_table)
    n_spurious = sum(v == 'spurious' for v in status.values())
    _progress('assemble', started, f"{observations.num_rows} output rows "
              f"({synthetic.num_rows} interpolated); {n_spurious} spurious trajectories; "
              "invariants hold")
    lap('assemble')

    traj = trajectory_table.to_pydict()
    counts = {
        'videos': len(videos), 'tracklets': len(tracklet_ids), 'links': len(links),
        'trajectories': len(trajectories), 'bridges': len(bridges),
        'n_observed': int(sum(traj['n_observed'])), 'n_recovered': int(sum(traj['n_recovered'])),
        'n_interpolated': int(sum(traj['n_interpolated'])),
        'n_recovered_tail': int(sum(traj['n_recovered_tail'])),
        'n_unassigned': int(observations['trajectory_id'].null_count),
        'decisions': {d: int(decision_counts.get(d, 0)) for d in DECISIONS},
        'candidate_pairs': dict(pair_stats),
        'spurious_trajectories': int(n_spurious),
        'identity_starts': int(starts['all']),
        'identity_starts_identity_only': int(starts['identity']),
        'claw_side_suppressed': int(sum(r.endswith('; ' + candidates.AXIS_FLIP_NOTE)
                                        for r in links_table['reason'].to_pylist())),
    }
    if (counts['n_recovered'] != len(recovered) or counts['n_interpolated'] != synthetic.num_rows
            or counts['n_recovered_tail'] != len(tail_rows)):
        raise RuntimeError("trajectory counts disagree with recovered/interpolated/tail rows")
    source = {'path': str(observations_path), 'sha256': digest, 'rows': obs.num_rows,
              'tracklets': len(tracklet_ids)}
    if per_file is not None:
        source['files'] = per_file
    gate = {'gate_model': cfg.gate_model, 'cost_model': cfg.cost_model,
            'assignment': cfg.assignment, 'unmatched_cost_mode': cfg.unmatched_cost_mode,
            **cfg.cost_thresholds()}
    extra: dict[str, pa.Table] = {}
    if cfg.export_pair_features:
        pair_table = pair_feature_export(endpoints, videos, cfg)
        if pair_table.num_rows != links_table.num_rows:
            raise RuntimeError(f"pair_features rows ({pair_table.num_rows}) differ from links rows "
                               f"({links_table.num_rows})")
        extra[features.PAIR_FEATURES_NAME] = pair_table
        lap('features')
    timings = {k: round(v, 6) for k, v in timings.items()}
    timings['total'] = round(sum(timings.values()), 6)   # every stage before the write
    summary = {'config': cfg.to_dict(), 'gate': gate, 'input': source, 'counts': counts,
               'versions': package_versions(), 'timings': timings}
    stale = out_dir / features.PAIR_FEATURES_NAME
    if force and not cfg.export_pair_features and stale.exists():
        stale.unlink()                                       # not listed in this run's marker
    marker = tables.write_outputs(out_dir, observations, trajectory_table, links_table, summary,
                                  force, extra=extra or None)
    _progress('write', started, f"outputs in {out_dir}")
    return marker
