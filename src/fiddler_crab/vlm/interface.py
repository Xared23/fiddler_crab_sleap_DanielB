#!/usr/bin/env python3

"""
The vision-model interface: what a model must provide to check blind strips.

A model is anything with ``name``, ``prompt_id``, ``needs_images`` and
``classify(strip) -> VlmCall``. Swapping models changes nothing else: calls,
repeats, the calls table and the scoring stay the same. ``MODELS`` maps the
names ``crab vlm call --model`` accepts to constructors; a real model is added
here once the collaborator says which VLM and prompt made the female training
labels, so the checking model can differ from it (docs/handoff_v008/VLM_PLAN.md,
step 2).

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
from typing import Callable, Dict, List, Protocol, Sequence, runtime_checkable

# ----- local modules -----
from fiddler_crab.vlm.calls import VlmCall, combine
from fiddler_crab.vlm.strips import Strip
from fiddler_crab.vlm.stub import StubModel

# ============================================================
# INTERFACE
# ============================================================


@runtime_checkable
class VisionModel(Protocol):
    """A model that answers the three label questions for one strip."""

    name: str
    prompt_id: str
    needs_images: bool

    def classify(self, strip: Strip) -> VlmCall:
        """One call on one strip; no flag, score or track is shown to the model."""
        ...


MODELS: Dict[str, Callable[[], VisionModel]] = {"stub": StubModel}

# ============================================================
# CALLING
# ============================================================


def classify_all(model: VisionModel, strips: Sequence[Strip], repeats: int = 2) -> List[Dict[str, object]]:
    """Ask ``model`` about every strip ``repeats`` times; one combined row per strip.

    Parameters
    ----------
    model : VisionModel
        The model.
    strips : Sequence[Strip]
        Strips to classify, each once per repeat, in order.
    repeats : int
        Calls per strip (the plan asks for two).

    Returns
    -------
    List[Dict[str, object]]
        Rows of the calls table (``fiddler_crab.vlm.calls.combine``).
    """
    if repeats < 1:
        raise ValueError(f"repeats must be at least 1, got {repeats}")
    assert isinstance(model, VisionModel), f"{model!r} does not implement VisionModel"
    rows = []
    for strip in strips:
        calls = [model.classify(strip) for _ in range(repeats)]
        assert all(c.item_id == strip.item_id for c in calls), f"model answered for another item than {strip.item_id}"
        rows.append(combine(calls))
    assert len(rows) == len(strips)
    return rows
