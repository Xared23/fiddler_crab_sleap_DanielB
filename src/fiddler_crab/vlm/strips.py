#!/usr/bin/env python3

"""
The evidence a vision model sees: the blind picture strips the human labellers see.

``load_strips`` reads a blind-sample folder made by ``crab review blind-sample``
(``labels.csv`` lists ``item_id`` and ``image``). ``render_strips`` draws strips
of the same layout for any tracks of a pilot run, with the drawing code of
``fiddler_crab.review.blind_sample``, so a model checking new tracks gets the
same kind of picture it was scored on. Neither shows a flag, score, track or
camera.

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, cast

# ============================================================
# STRIPS
# ============================================================


@dataclass(frozen=True)
class Strip:
    """One picture strip: a blind item id and its image file."""

    item_id: str
    image: Path


def load_strips(sample: Path, require_images: bool = True) -> List[Strip]:
    """The strips of a blind-sample folder, in ``labels.csv`` order.

    The strip images are git-ignored (pinned in ``PAYLOAD_SHA256SUMS``), so a
    checkout without them can still run a model that needs no images.
    """
    import pandas as pd

    table = pd.read_csv(sample / "labels.csv", dtype=str, keep_default_na=False, usecols=["item_id", "image"])
    strips = [Strip(str(r.item_id), sample / str(r.image)) for r in table.itertuples()]
    assert len({s.item_id for s in strips}) == len(strips), f"{sample}: repeated item ids"
    missing = [s.image for s in strips if not s.image.is_file()]
    if require_images and missing:
        raise FileNotFoundError(f"{len(missing)} strip images missing under {sample}, first {missing[0]}")
    return strips


def render_strips(pilot: Path, video: Path, tracks: Sequence[int], out_dir: Path, n_frames: int) -> List[Strip]:
    """Draw one strip per pilot track (item id ``T<track>``), as the blind sample draws them.

    Parameters
    ----------
    pilot : Path
        Pilot output folder (``tracks.csv``, ``track_points.csv.gz``).
    video : Path
        The video the pilot ran on.
    tracks : Sequence[int]
        Track ids to draw.
    out_dir : Path
        Folder for ``T<track>.jpg``.
    n_frames : int
        Video length in frames (tiles are clamped to it).

    Returns
    -------
    List[Strip]
        One per track, in the order given.
    """
    import pandas as pd

    from fiddler_crab.review.blind_sample import render_camera, tile_plan

    assert len(set(tracks)) == len(tracks) and tracks, "tracks must be distinct and not empty"
    table = pd.read_csv(pilot / "tracks.csv")
    items = table[table["track"].isin(tracks)].copy()
    assert len(items) == len(tracks), f"tracks not in {pilot / 'tracks.csv'}: {set(tracks) - set(items['track'])}"
    items["item_id"] = [f"T{int(t)}" for t in items["track"]]
    points = pd.read_csv(pilot / "track_points.csv.gz", usecols=["track", "frame", "x", "y", "kind"])
    points = points[(points["kind"] == "real") & points["track"].isin(tracks)]
    by_track: Dict[int, "pd.DataFrame"] = {}
    for t, g in points.groupby("track"):
        by_track[int(cast(int, t))] = g
    plans: Dict[str, list] = {f"T{int(t)}": tile_plan(by_track[int(t)], n_frames) for t in items["track"]}
    wide: Dict[str, tuple] = {iid: plans[iid][1 + (len(plans[iid]) - 2) // 2][:3] for iid in plans}
    out_dir.mkdir(parents=True, exist_ok=True)
    render_camera(video, items, plans, wide, out_dir)
    strips = [Strip(f"T{int(t)}", out_dir / f"T{int(t)}.jpg") for t in tracks]
    assert all(s.image.is_file() for s in strips)
    return strips
