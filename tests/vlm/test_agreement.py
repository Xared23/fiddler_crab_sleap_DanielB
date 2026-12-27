#!/usr/bin/env python3

"""
Tests for fiddler_crab.vlm.agreement: exact intervals, per-group scores and the hand-over bar.

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import json
import sys
from pathlib import Path
from typing import Dict, List

# ----- numerics -----
import pandas as pd
import pytest

# ----- testing -----
from hypothesis import example, given, settings
from hypothesis import strategies as st
from scipy.stats import binomtest

# ----- local modules -----
from fiddler_crab import cli
from fiddler_crab.vlm import agreement as ag
from fiddler_crab.vlm import calls as vc
from fiddler_crab.vlm.interface import classify_all
from fiddler_crab.vlm.strips import Strip
from fiddler_crab.vlm.stub import StubModel

# ============================================================
# HELPERS
# ============================================================


def build(human: Dict[str, tuple], model: Dict[str, tuple], groups: Dict[str, str]):
    """Labels, calls and key tables for items ``human`` (answers per item)."""
    labels = pd.DataFrame([{"item_id": i, "image": "", "is_crab": a[0], "sex": a[1], "one_animal": a[2],
                            "notes": "", "labeller": "AB"} for i, a in human.items()])
    stub = StubModel(model)
    calls = vc.calls_table(classify_all(stub, [Strip(i, Path(i)) for i in human]))
    key = pd.DataFrame({"item_id": list(groups), "group": list(groups.values())})
    return labels, calls, key

# ============================================================
# INTERVALS
# ============================================================


@settings(max_examples=200, deadline=None)
@given(n=st.integers(1, 400), data=st.data(), confidence=st.sampled_from([0.9, 0.95, 0.99]))
@example(n=59, data=None, confidence=0.95)
def test_clopper_pearson_matches_scipy_exact_interval(n: int, data, confidence: float) -> None:
    k = n if data is None else data.draw(st.integers(0, n))
    lower, upper = ag.clopper_pearson(k, n, confidence)
    ci = binomtest(k, n).proportion_ci(confidence_level=confidence, method="exact")
    assert lower == pytest.approx(ci.low, abs=1e-12) and upper == pytest.approx(ci.high, abs=1e-12)
    assert lower <= k / n <= upper


def test_clopper_pearson_edges() -> None:
    assert ag.clopper_pearson(0, 0) == (0.0, 1.0)
    # all correct: the two-sided 95% lower bound is 0.025 ** (1 / n), so a group reaches the
    # 0.95 bar only with at least 72 not_crab calls and none wrong
    assert ag.clopper_pearson(59, 59)[0] == pytest.approx(0.025 ** (1 / 59), rel=1e-9)
    assert ag.clopper_pearson(71, 71)[0] < 0.95 <= ag.clopper_pearson(72, 72)[0]
    for bad in [(3, 2, 0.95), (-1, 2, 0.95), (1, 2, 1.0)]:
        with pytest.raises(ValueError):
            ag.clopper_pearson(*bad)

# ============================================================
# SCORES
# ============================================================


def test_score_counts_coverage_agreement_and_precision() -> None:
    human = {"B1": ("not_crab", "", ""), "B2": ("not_crab", "", ""), "B3": ("crab", "female", "yes"),
             "B4": ("unsure", "", ""), "B5": ("crab", "male", "no")}
    model = {"B1": ("not_crab", "", ""), "B2": ("unsure", "unsure", "unsure"), "B3": ("not_crab", "", ""),
             "B4": ("crab", "female", "yes"), "B5": ("crab", "male", "yes")}
    groups = {"B1": "weak", "B2": "weak", "B3": "weak", "B4": "unflagged", "B5": "unflagged"}
    report = ag.score(*build(human, model, groups))
    weak, everything = report["groups"]["weak"], report["groups"]["all"]
    assert weak["is_crab"]["coverage"]["k"] == 2 and weak["is_crab"]["coverage"]["n"] == 3
    assert weak["is_crab"]["agreement"]["k"] == 1 and weak["is_crab"]["agreement"]["n"] == 2
    assert (weak["not_crab_precision"]["k"], weak["not_crab_precision"]["n"]) == (1, 2)
    assert everything["items"] == 5 and everything["one_animal"]["agreement"]["k"] == 0
    assert report["groups"]["motionless"]["items"] == 0 and not report["groups"]["motionless"]["hand_to_model"]


@pytest.mark.parametrize("n_items, n_wrong, handed", [(80, 0, True), (80, 2, False), (20, 0, False)])
def test_group_is_handed_over_only_above_the_bar(n_items: int, n_wrong: int, handed: bool) -> None:
    human = {f"B{i}": ("crab" if i < n_wrong else "not_crab", "female" if i < n_wrong else "",
                       "yes" if i < n_wrong else "") for i in range(n_items)}
    model = {i: ("not_crab", "", "") for i in human}
    report = ag.score(*build(human, model, {i: "motionless" for i in human}), bar=0.95)
    assert report["groups"]["motionless"]["hand_to_model"] is handed


@settings(max_examples=40, deadline=None)
@given(answers=st.lists(st.tuples(st.sampled_from(["crab", "not_crab", "unsure"]),
                                  st.sampled_from(["crab", "not_crab", "unsure"])), min_size=1, max_size=40))
def test_scores_stay_consistent(answers: List[tuple]) -> None:
    def full(a: str) -> tuple:
        return (a, "female", "yes") if a == "crab" else (a, "", "") if a == "not_crab" else (a, a, a)

    human = {f"B{i}": full(h) for i, (h, _) in enumerate(answers)}
    model = {f"B{i}": full(m) for i, (_, m) in enumerate(answers)}
    s = ag.score(*build(human, model, {i: "weak" for i in human}))["groups"]["weak"]["is_crab"]
    assert s["agreement"]["n"] == s["coverage"]["k"] <= s["coverage"]["n"]
    assert s["coverage"]["n"] == sum(h != "unsure" for h, _ in answers)
    assert s["agreement"]["k"] == sum(h == m != "unsure" for h, m in answers)


def test_score_refuses_items_missing_from_the_key() -> None:
    labels, calls, key = build({"B1": ("crab", "female", "yes")}, {}, {"B2": "weak"})
    with pytest.raises(ValueError, match="not in the key"):
        ag.score(labels, calls, key)


def test_human_ceiling_between_two_labellers() -> None:
    a, _, key = build({"B1": ("crab", "female", "yes"), "B2": ("not_crab", "", "")}, {}, {"B1": "weak", "B2": "weak"})
    b = a.assign(is_crab=["crab", "crab"], sex=["female", "male"], one_animal=["yes", "yes"])
    ceiling = ag.human_ceiling(a, b, key)
    assert ceiling["weak"]["is_crab"]["agreement"]["k"] == 1 and "hand_to_model" not in ceiling["weak"]

# ============================================================
# THE COMMAND
# ============================================================


def test_cli_scores_two_labellers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    labels, calls, key = build({"B1": ("crab", "female", "yes"), "B2": ("not_crab", "", "")},
                               {"B1": ("crab", "female", "yes")}, {"B1": "weak", "B2": "unflagged"})
    labels.to_csv(tmp_path / "labels_AB.csv", index=False)
    labels.to_csv(tmp_path / "labels_CD.csv", index=False)
    vc.write_calls(calls, tmp_path / "vlm_calls.parquet")
    key.to_csv(tmp_path / "KEY.csv", index=False)
    monkeypatch.delitem(sys.modules, "fiddler_crab.vlm.agreement", raising=False)
    monkeypatch.setattr(sys, "argv", ["crab"])
    cli.main(["vlm", "score", "--calls", str(tmp_path / "vlm_calls.parquet"), "--key", str(tmp_path / "KEY.csv"),
              "--labels", str(tmp_path / "labels_AB.csv"), "--labels", str(tmp_path / "labels_CD.csv"),
              "--out", str(tmp_path / "out/agreement.json")])
    report = json.loads((tmp_path / "out/agreement.json").read_text())
    assert report["models"] == ["stub"] and len(report["labellers"]) == 2
    assert report["human_ceiling"]["all"]["is_crab"]["agreement"]["share"] == 1.0
    assert report["groups_handed_to_model"] == []
