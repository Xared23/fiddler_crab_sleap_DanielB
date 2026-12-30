#!/usr/bin/env python3

"""
Fixtures for tools that decode video: a tiny synthetic video whose frames say their index.

Frame ``i`` shows ``i`` in binary as 8 vertical stripes (black 0, white 1), encoded
at 30000/1001 fps with time base 1/30000 like the crab videos. Lossy coding moves
pixel values by a few levels but cannot flip a stripe, so a decoder that returns
the wrong frame is caught by the picture, not only by the frame count.

A test folder uses them through its conftest.py:
``from video_fixtures import frame_index, grey_video  # noqa: F401``.

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
from fractions import Fraction
from pathlib import Path
from typing import Callable

# ----- numerics -----
import numpy as np

# ----- testing -----
import pytest

# ============================================================
# CONSTANTS
# ============================================================

N_FRAMES = 200                       # more than SEEK_JUMP (90), so seeks are exercised
BITS, STRIPE = 8, 16                 # 8 stripes of 16 px (two 8 px codec blocks)
WIDTH, HEIGHT = BITS * STRIPE, 64
TIME_BASE = Fraction(1, 30000)
PTS_PER_FRAME = 1001

# ============================================================
# HELPERS
# ============================================================


def stripes(i: int) -> np.ndarray:
    """RGB frame showing ``i`` as BITS stripes, most significant bit on the left."""
    assert 0 <= i < 2 ** BITS, i
    bits = [(i >> (BITS - 1 - k)) & 1 for k in range(BITS)]
    row = np.repeat(np.array(bits, np.uint8) * 255, STRIPE)
    return np.broadcast_to(row[None, :, None], (HEIGHT, WIDTH, 3)).copy()


def read_stripes(rgb: np.ndarray) -> int:
    """Index a frame shows, read from the middle of each stripe."""
    assert rgb.shape == (HEIGHT, WIDTH, 3), rgb.shape
    centres = rgb[:, STRIPE // 2::STRIPE].mean(axis=(0, 2))
    assert len(centres) == BITS, centres
    return int("".join("1" if v > 127 else "0" for v in centres), 2)

# ============================================================
# FIXTURES
# ============================================================


@pytest.fixture(scope="session")
def grey_video(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """An MPEG-4 file whose frame ``i`` shows ``i`` in binary; a key frame every 12 frames."""
    import av

    path = tmp_path_factory.mktemp("video") / "grey.mp4"
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=Fraction(30000, 1001))
        stream.width, stream.height, stream.pix_fmt = WIDTH, HEIGHT, "yuv420p"
        stream.time_base = TIME_BASE
        stream.codec_context.gop_size = 12
        stream.bit_rate = 20_000_000
        for i in range(N_FRAMES):
            frame = av.VideoFrame.from_ndarray(stripes(i), format="rgb24")
            frame.pts, frame.time_base = i * PTS_PER_FRAME, TIME_BASE
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    assert path.stat().st_size > 0, path
    return path


@pytest.fixture(scope="session")
def frame_index() -> Callable[[np.ndarray], int]:
    """Reads the index a decoded ``grey_video`` frame shows."""
    assert all(read_stripes(stripes(i)) == i for i in range(N_FRAMES))
    return read_stripes

