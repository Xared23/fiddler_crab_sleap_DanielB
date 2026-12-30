#!/usr/bin/env python3

"""
Vision-model calls on blind strips: the record of one answer, repeats, and the calls table.

A call answers the three questions the human labellers answer
(checks/female_blind_labels_v001/INSTRUCTIONS.md): ``is_crab``, ``sex`` and
``one_animal``. Each strip is asked ``repeats`` times; a question whose answers
differ becomes ``unsure`` (docs/handoff_v008/VLM_PLAN.md, step 2).

The calls never mix with the human labels (step 4). In ``vlm_calls.parquet``
every column but ``item_id`` starts with ``vlm_``; ``read_labels`` refuses a
labels table that carries any such column, ``write_calls`` refuses to write
over a labels file, and ``side_by_side`` joins the two only as separate
columns for scoring.

``crab vlm call --sample <blind-sample folder> --model stub --out <folder>``
writes the table. The only model so far is ``stub``, which answers ``unsure``
to everything: the real model waits on which VLM made the training labels.

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Sequence

# ----- numerics -----
import pandas as pd

# ============================================================
# CONSTANTS
# ============================================================

UNSURE = "unsure"
ANSWERS: Dict[str, frozenset] = {
    "is_crab": frozenset({"crab", "not_crab", UNSURE}),
    "sex": frozenset({"female", "male", UNSURE, ""}),
    "one_animal": frozenset({"yes", "no", UNSURE, ""}),
}
QUESTIONS = tuple(ANSWERS)
PREFIX = "vlm_"
LABEL_COLUMNS = ("item_id", "image", "is_crab", "sex", "one_animal", "notes", "labeller")
CALL_COLUMNS = ("item_id", "vlm_model", "vlm_prompt_id", "vlm_is_crab", "vlm_sex", "vlm_one_animal",
                "vlm_n_calls", "vlm_consistent", "vlm_raw")

# ============================================================
# ONE CALL
# ============================================================


@dataclass(frozen=True)
class VlmCall:
    """One model answer for one strip; answers are checked against ``ANSWERS``."""

    item_id: str
    is_crab: str
    sex: str
    one_animal: str
    model: str
    prompt_id: str
    raw: str = ""

    def __post_init__(self) -> None:
        for q in QUESTIONS:
            value = getattr(self, q)
            if value not in ANSWERS[q]:
                raise ValueError(f"{self.item_id}: {q}={value!r} is not one of {sorted(ANSWERS[q])}")
        if self.is_crab != "crab" and {self.sex, self.one_animal} - {"", UNSURE}:
            raise ValueError(f"{self.item_id}: sex/one_animal answered for a non-crab")
        assert self.item_id and self.model, (self.item_id, self.model)


def combine(calls: Sequence[VlmCall]) -> Dict[str, object]:
    """One row of the calls table from the repeats of one strip: disagreeing answers become unsure."""
    assert calls, "no calls to combine"
    first = calls[0]
    assert all((c.item_id, c.model, c.prompt_id) == (first.item_id, first.model, first.prompt_id) for c in calls)
    row: Dict[str, object] = {"item_id": first.item_id, "vlm_model": first.model, "vlm_prompt_id": first.prompt_id}
    consistent = True
    for q in QUESTIONS:
        values = {getattr(c, q) for c in calls}
        consistent &= len(values) == 1
        row[PREFIX + q] = values.pop() if len(values) == 1 else UNSURE
    row.update({"vlm_n_calls": len(calls), "vlm_consistent": consistent,
                "vlm_raw": json.dumps([c.raw for c in calls])})
    assert tuple(row) == CALL_COLUMNS
    return row

# ============================================================
# TABLES
# ============================================================


def calls_table(rows: Sequence[Mapping[str, object]]) -> pd.DataFrame:
    """The calls table, columns in ``CALL_COLUMNS`` order, one row per item."""
    table = pd.DataFrame(list(rows), columns=list(CALL_COLUMNS))
    assert table["item_id"].is_unique, "an item has two rows"
    assert all(c == "item_id" or c.startswith(PREFIX) for c in table.columns)
    return table


def write_calls(table: pd.DataFrame, path: Path) -> None:
    """Write ``vlm_calls.parquet``; refuses a labels file or a table with non-``vlm_`` columns."""
    if path.name.startswith("labels") or path.suffix != ".parquet":
        raise ValueError(f"refusing to write VLM calls to {path}: calls go to their own .parquet file")
    assert tuple(table.columns) == CALL_COLUMNS, list(table.columns)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(path, index=False)
    assert path.is_file()


def read_labels(path: Path) -> pd.DataFrame:
    """A human labels CSV, answers normalized; refuses one that carries VLM columns."""
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    vlm = [c for c in table.columns if c.startswith(PREFIX)]
    if vlm:
        raise ValueError(f"{path} has VLM columns {vlm}: human labels must not contain model calls")
    missing = set(LABEL_COLUMNS) - set(table.columns)
    if missing:
        raise ValueError(f"{path} lacks label columns {sorted(missing)}")
    for q in QUESTIONS:
        table[q] = table[q].str.strip().str.lower()
        bad = set(table[q]) - ANSWERS[q] - {""}
        if bad:
            raise ValueError(f"{path}: {q} has values {sorted(bad)}")
    assert table["item_id"].is_unique, f"{path}: an item is labelled twice"
    return table


def side_by_side(labels: pd.DataFrame, calls: pd.DataFrame) -> pd.DataFrame:
    """Human answers and VLM calls on one row per item, in separate columns (for scoring only)."""
    assert not [c for c in labels.columns if c.startswith(PREFIX)], "labels carry VLM columns"
    assert all(c == "item_id" or c.startswith(PREFIX) for c in calls.columns), "calls carry non-VLM columns"
    joined = labels.merge(calls, on="item_id", how="left", validate="one_to_one")
    assert len(joined) == len(labels)
    return joined

# ============================================================
# __main__
# ============================================================


if __name__ == "__main__":

    from fiddler_crab.vlm.interface import MODELS, classify_all
    from fiddler_crab.vlm.strips import load_strips

    parser = argparse.ArgumentParser(prog="crab vlm call", description=__doc__.split("\n\n")[0])

    # ----- required -----
    parser.add_argument("--sample", type=Path, required=True, help="blind-sample folder (labels.csv, items/)")
    parser.add_argument("--out", type=Path, required=True, help="output folder for vlm_calls.parquet")

    # ----- optional -----
    parser.add_argument("--model", choices=sorted(MODELS), default="stub")
    parser.add_argument("--repeats", type=int, default=2, help="calls per strip; disagreements become unsure")

    args = parser.parse_args()

    # =========================================================
    # CALL
    # =========================================================
    model = MODELS[args.model]()
    strips = load_strips(args.sample, require_images=model.needs_images)
    table = calls_table(classify_all(model, strips, args.repeats))
    write_calls(table, args.out / "vlm_calls.parquet")
    counts: List[str] = [f"{q}: {table[PREFIX + q].value_counts().to_dict()}" for q in QUESTIONS]
    print(f"{len(table)} strips, model {args.model}, {args.repeats} calls each; " + "; ".join(counts), flush=True)
