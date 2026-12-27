#!/usr/bin/env python3

"""
Table schemas shared by the tracklet and gap-bridging stages.

The observation table (one row per detection, accepted or rejected) and the
tracklet table were defined in the sha256-pinned ``prediction_finalize``,
which the package must not import (it pulls in the frozen male tracker).
These are copies; ``tests/test_schema_equivalence.py`` checks that they equal
the originals field for field, so a stage that writes ``OBS_SCHEMA`` here
writes the same parquet columns the pinned pipeline wrote.

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
from typing import List, Tuple

# ----- numerics -----
import pyarrow as pa

# ============================================================
# CONSTANTS
# ============================================================

# Male skeleton, in the order the v007 model emits its keypoints. Females have
# one node (FBody), which fills ``body_*`` and ``shell_*``; the rest stay empty.
NODES: List[str] = ["Shell", "Shoulder", "Elbow", "Claw", "Arm"]

_NODE_FIELDS: Tuple[Tuple[str, pa.DataType], ...] = (
    ("x", pa.float64()), ("y", pa.float64()), ("score", pa.float64()), ("visible", pa.bool_()))

OBS_SCHEMA = pa.schema([
    ("video_id", pa.string()), ("frame", pa.int64()), ("instance_index", pa.int32()),
    ("raw_instance_id", pa.int64()), ("detection_id", pa.string()),
    ("tracklet_id", pa.string()), ("tracklet_local_id", pa.int64()),
    ("accepted_for_tracking", pa.bool_()), ("rejection_reason", pa.string()),
    ("incoming_reason", pa.string()), ("instance_score", pa.float64()),
    ("body_x", pa.float64()), ("body_y", pa.float64()), ("body_score", pa.float64()),
    ("centroid_source", pa.string()), ("water", pa.bool_()),
] + [(f"{node.lower()}_{suffix}", kind) for node in NODES for suffix, kind in _NODE_FIELDS])

TRACK_SCHEMA = pa.schema([
    ("tracklet_id", pa.string()), ("tracklet_local_id", pa.int64()), ("video_id", pa.string()),
    ("start_frame", pa.int64()), ("end_frame", pa.int64()), ("length", pa.int64()),
    ("start_reason", pa.string()), ("termination_reason", pa.string())])

assert len(OBS_SCHEMA) == 16 + 4 * len(NODES), len(OBS_SCHEMA)
assert len(set(OBS_SCHEMA.names)) == len(OBS_SCHEMA), "duplicate observation column"
