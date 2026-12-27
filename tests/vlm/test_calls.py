#!/usr/bin/env python3

"""
Tests for fiddler_crab.vlm.calls, interface and stub: answers, repeats, and keeping calls apart from labels.

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import sys
from pathlib import Path
from typing import List

# ----- numerics -----
import pandas as pd
import pytest

# ----- testing -----
from hypothesis import example, given, settings
from hypothesis import strategies as st

# ----- local modules -----
from fiddler_crab import cli
from fiddler_crab.paths import PROJECT_ROOT
from fiddler_crab.vlm import calls as vc
from fiddler_crab.vlm.interface import MODELS, VisionModel, classify_all
from fiddler_crab.vlm.strips import Strip, load_strips
from fiddler_crab.vlm.stub import StubModel

# ============================================================
# CONSTANTS
# ============================================================

SAMPLE = PROJECT_ROOT / "checks/female_blind_labels_v001"
CRAB_ANSWERS = st.tuples(st.sampled_from(["crab"]), st.sampled_from(["female", "male", "unsure"]),
                         st.sampled_from(["yes", "no", "unsure"]))
ANY_ANSWERS = CRAB_ANSWERS | st.just(("not_crab", "", "")) | st.just(("unsure", "unsure", "unsure"))

# ============================================================
# HELPERS
# ============================================================


def strips(n: int) -> List[Strip]:
    """``n`` strips with made-up image paths (the stub reads no images)."""
    return [Strip(f"B{i:03d}", Path(f"/nowhere/B{i:03d}.jpg")) for i in range(n)]


def labels_csv(path: Path, rows: List[dict]) -> Path:
    """A labels CSV with the blind sample's columns."""
    table = pd.DataFrame(rows, columns=list(vc.LABEL_COLUMNS)).fillna("")
    table.to_csv(path, index=False)
    return path

# ============================================================
# ONE CALL
# ============================================================


@given(answer=ANY_ANSWERS)
def test_valid_answers_make_a_call(answer: tuple) -> None:
    call = vc.VlmCall("B001", *answer, model="m", prompt_id="p")
    assert (call.is_crab, call.sex, call.one_animal) == answer


@pytest.mark.parametrize("answer", [("yes", "", ""), ("crab", "f", "yes"), ("crab", "male", "maybe"),
                                    ("not_crab", "female", ""), ("unsure", "", "yes")])
def test_invalid_answers_are_refused(answer: tuple) -> None:
    with pytest.raises(ValueError):
        vc.VlmCall("B001", *answer, model="m", prompt_id="p")

# ============================================================
# REPEATS
# ============================================================


@settings(max_examples=60, deadline=None)
@given(answers=st.lists(ANY_ANSWERS, min_size=1, max_size=4))
@example(answers=[("crab", "female", "yes"), ("crab", "male", "yes")])
def test_combine_keeps_agreed_answers_and_marks_the_rest_unsure(answers: List[tuple]) -> None:
    row = vc.combine([vc.VlmCall("B001", *a, model="m", prompt_id="p", raw=str(i)) for i, a in enumerate(answers)])
    for k, q in enumerate(vc.QUESTIONS):
        values = {a[k] for a in answers}
        assert row["vlm_" + q] == (values.pop() if len(values) == 1 else "unsure")
    assert row["vlm_n_calls"] == len(answers)
    assert row["vlm_consistent"] == (len(set(answers)) == 1)


def test_combine_refuses_calls_on_different_items() -> None:
    a = vc.VlmCall("B001", "crab", "female", "yes", "m", "p")
    with pytest.raises(AssertionError):
        vc.combine([a, vc.VlmCall("B002", "crab", "female", "yes", "m", "p")])


def test_flaky_item_becomes_unsure_with_two_calls() -> None:
    model = StubModel({"B000": ("crab", "female", "yes"), "B001": ("crab", "male", "no")}, flaky=["B001"])
    rows = classify_all(model, strips(3), repeats=2)
    assert [r["vlm_is_crab"] for r in rows] == ["crab", "unsure", "unsure"]
    assert [r["vlm_consistent"] for r in rows] == [True, False, True]
    assert model.calls == {"B000": 2, "B001": 2, "B002": 2}


def test_classify_all_checks_its_arguments() -> None:
    assert isinstance(StubModel(), VisionModel) and set(MODELS) == {"stub"}
    with pytest.raises(ValueError, match="repeats"):
        classify_all(StubModel(), strips(1), repeats=0)
    with pytest.raises(AssertionError, match="VisionModel"):
        classify_all(object(), strips(1))  # type: ignore[arg-type]

# ============================================================
# KEEPING CALLS APART FROM LABELS
# ============================================================


def test_calls_table_round_trip_and_labels_refusal(tmp_path: Path) -> None:
    table = vc.calls_table(classify_all(StubModel(), strips(4)))
    vc.write_calls(table, tmp_path / "vlm_calls.parquet")
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / "vlm_calls.parquet"), table)
    for bad in ("labels.csv", "labels_AB.parquet", "calls.csv"):
        with pytest.raises(ValueError, match="refusing"):
            vc.write_calls(table, tmp_path / bad)


def test_read_labels_refuses_vlm_columns_and_bad_values(tmp_path: Path) -> None:
    good = labels_csv(tmp_path / "labels.csv", [{"item_id": "B001", "image": "i", "is_crab": " Crab ",
                                                 "sex": "female", "one_animal": "yes"}])
    assert vc.read_labels(good)["is_crab"].tolist() == ["crab"]
    mixed = pd.read_csv(good).assign(vlm_is_crab="crab")
    mixed.to_csv(tmp_path / "mixed.csv", index=False)
    with pytest.raises(ValueError, match="must not contain model calls"):
        vc.read_labels(tmp_path / "mixed.csv")
    bad = labels_csv(tmp_path / "bad.csv", [{"item_id": "B001", "image": "i", "is_crab": "probably"}])
    with pytest.raises(ValueError, match="is_crab"):
        vc.read_labels(bad)
    pd.DataFrame({"item_id": ["B001"]}).to_csv(tmp_path / "short.csv", index=False)
    with pytest.raises(ValueError, match="lacks"):
        vc.read_labels(tmp_path / "short.csv")


def test_side_by_side_keeps_columns_apart(tmp_path: Path) -> None:
    labels = vc.read_labels(labels_csv(tmp_path / "labels.csv", [
        {"item_id": f"B{i:03d}", "image": "i", "is_crab": "crab"} for i in range(3)]))
    joined = vc.side_by_side(labels, vc.calls_table(classify_all(StubModel(), strips(2))))
    assert len(joined) == 3 and joined["vlm_is_crab"].isna().sum() == 1
    assert {"is_crab", "vlm_is_crab"} <= set(joined.columns)
    with pytest.raises(AssertionError):
        vc.side_by_side(joined, vc.calls_table([]))

# ============================================================
# STRIPS AND THE COMMAND
# ============================================================


def test_load_strips_reads_the_blind_sample() -> None:
    found = load_strips(SAMPLE, require_images=False)
    assert len(found) == 400 and found[0].item_id == "B001"
    assert found[0].image == SAMPLE / "items/B001.jpg"


def test_load_strips_refuses_missing_images(tmp_path: Path) -> None:
    labels_csv(tmp_path / "labels.csv", [{"item_id": "B001", "image": "items/B001.jpg"}])
    with pytest.raises(FileNotFoundError, match="missing"):
        load_strips(tmp_path)
    assert len(load_strips(tmp_path, require_images=False)) == 1


def test_cli_writes_the_calls_table(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                    capsys: pytest.CaptureFixture) -> None:
    monkeypatch.delitem(sys.modules, "fiddler_crab.vlm.calls", raising=False)
    monkeypatch.setattr(sys, "argv", ["crab"])
    cli.main(["vlm", "call", "--sample", str(SAMPLE), "--out", str(tmp_path), "--repeats", "3"])
    table = pd.read_parquet(tmp_path / "vlm_calls.parquet")
    assert len(table) == 400 and set(table["vlm_is_crab"]) == {"unsure"} and set(table["vlm_n_calls"]) == {3}
    assert "400 strips" in capsys.readouterr().out
