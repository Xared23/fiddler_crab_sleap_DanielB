#!/usr/bin/env python3

"""
A stand-in vision model for tests and for wiring the pipeline before a real model is chosen.

``StubModel()`` answers ``unsure`` to everything, so a run with it automates
nothing: every strip goes to a person. Tests pass ``answers`` (item id to
``(is_crab, sex, one_animal)``) and, to exercise the repeat rule, ``flaky``
items whose answer alternates between calls.

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
from typing import Dict, Iterable, Mapping, Optional, Tuple

# ----- local modules -----
from fiddler_crab.vlm.calls import UNSURE, VlmCall
from fiddler_crab.vlm.strips import Strip

# ============================================================
# CONSTANTS
# ============================================================

Answer = Tuple[str, str, str]
DEFAULT: Answer = (UNSURE, UNSURE, UNSURE)

# ============================================================
# MODEL
# ============================================================


class StubModel:
    """Fixed answers per item (default: unsure to every question)."""

    needs_images = False

    def __init__(self, answers: Optional[Mapping[str, Answer]] = None, flaky: Iterable[str] = (),
                 name: str = "stub", prompt_id: str = "none") -> None:
        self.answers: Dict[str, Answer] = dict(answers or {})
        self.flaky = frozenset(flaky)
        self.name, self.prompt_id = name, prompt_id
        self.calls: Dict[str, int] = {}
        assert all(len(a) == 3 for a in self.answers.values()), "answers are (is_crab, sex, one_animal)"

    def classify(self, strip: Strip) -> VlmCall:
        """The fixed answer; a flaky item says ``not_crab`` on every second call."""
        n = self.calls.get(strip.item_id, 0)
        self.calls[strip.item_id] = n + 1
        is_crab, sex, one_animal = self.answers.get(strip.item_id, DEFAULT)
        if strip.item_id in self.flaky and n % 2 == 1:
            is_crab, sex, one_animal = "not_crab", "", ""
        call = VlmCall(strip.item_id, is_crab, sex, one_animal, self.name, self.prompt_id,
                       raw=f"stub call {n + 1}")
        assert call.item_id == strip.item_id
        return call
