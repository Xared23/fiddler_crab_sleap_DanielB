#!/usr/bin/env python3

"""
Score vision-model calls against blind human labels, one pilot flag group at a time.

For each group (``male_overlap``, ``motionless``, ``weak``, ``unflagged``, and
``all``; from the sample's ``_key/KEY.csv``) and each question, among items a
person answered (not ``unsure`` or blank):

- ``coverage``: share the model answered (not ``unsure``);
- ``agreement``: share of those answers equal to the person's, with its exact
  (Clopper-Pearson) interval.

For ``is_crab`` the score also gives ``not_crab_precision``: of the items the
model called ``not_crab``, the share the person also called ``not_crab``. That
is what deciding to drop tracks without review rests on, so a group is handed
to the model (``hand_to_model``) only when the lower end of that interval
reaches ``bar``, a value fixed before scoring (VLM_PLAN step 3; default 0.95
at 95% confidence). Every ``unsure`` call still goes to a person.

With two labellers' files, the same numbers between the two people give the
human-to-human ceiling.

    crab vlm score --calls vlm_calls.parquet --key _key/KEY.csv --labels labels_AB.csv \
        [--labels labels_CD.csv] --out agreement.json

Sam Dawley
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

# ----- numerics -----
import numpy as np
import pandas as pd

# ----- local modules -----
from fiddler_crab.vlm.calls import PREFIX, QUESTIONS, UNSURE, read_labels, side_by_side

# ============================================================
# CONSTANTS
# ============================================================

GROUPS = ("male_overlap", "motionless", "weak", "unflagged")
CONFIDENCE = 0.95
BAR = 0.95

# ============================================================
# INTERVALS
# ============================================================


def clopper_pearson(k: int, n: int, confidence: float = CONFIDENCE) -> Tuple[float, float]:
    """Exact two-sided binomial interval for ``k`` successes in ``n`` trials; (0, 1) when n = 0."""
    from scipy.stats import beta

    if not (0 <= k <= n) or not 0.0 < confidence < 1.0:
        raise ValueError(f"need 0 <= k <= n and 0 < confidence < 1, got k={k}, n={n}, confidence={confidence}")
    if n == 0:
        return 0.0, 1.0
    alpha = 1.0 - confidence
    lower = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    upper = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    assert 0.0 <= lower <= k / n <= upper <= 1.0, (lower, k / n, upper)
    return lower, upper


def rate(k: int, n: int, confidence: float = CONFIDENCE) -> Dict[str, object]:
    """``k``, ``n``, the share and its interval as a JSON-ready record."""
    lower, upper = clopper_pearson(k, n, confidence)
    return {"k": int(k), "n": int(n), "share": None if n == 0 else k / n, "lower": lower, "upper": upper}

# ============================================================
# SCORING
# ============================================================


def decided(values: pd.Series) -> np.ndarray:
    """True where an answer was given (not unsure, not blank)."""
    return ~values.isin([UNSURE, ""]).to_numpy() & values.notna().to_numpy()


def score_group(rows: pd.DataFrame, reference: str, candidate: str, confidence: float, bar: float) -> Dict:
    """Coverage and agreement of ``candidate`` answers against ``reference`` answers on ``rows``.

    Column names are ``<reference><question>`` and ``<candidate><question>``,
    e.g. ``""`` and ``"vlm_"``.
    """
    out: Dict[str, object] = {"items": int(len(rows))}
    for q in QUESTIONS:
        ref, cand = rows[reference + q].fillna(""), rows[candidate + q].fillna("")
        labelled = decided(ref)
        answered = labelled & decided(cand)
        agree = answered & (ref.to_numpy() == cand.to_numpy())
        out[q] = {"coverage": rate(int(answered.sum()), int(labelled.sum()), confidence),
                  "agreement": rate(int(agree.sum()), int(answered.sum()), confidence)}
    ref, cand = rows[reference + "is_crab"].fillna(""), rows[candidate + "is_crab"].fillna("")
    called = decided(ref) & (cand.to_numpy() == "not_crab")
    right = called & (ref.to_numpy() == "not_crab")
    n_called, n_right = int(called.sum()), int(right.sum())
    precision = rate(n_right, n_called, confidence)
    out["not_crab_precision"] = precision
    out["hand_to_model"] = bool(n_called > 0 and clopper_pearson(n_right, n_called, confidence)[0] >= bar)
    return out


def score(labels: pd.DataFrame, calls: pd.DataFrame, key: pd.DataFrame, confidence: float = CONFIDENCE,
          bar: float = BAR) -> Dict[str, object]:
    """Per-group scores of the VLM calls against one labeller's answers (see module docstring)."""
    rows = side_by_side(labels, calls).merge(key[["item_id", "group"]], on="item_id", how="left",
                                             validate="one_to_one")
    if rows["group"].isna().any():
        raise ValueError(f"{int(rows['group'].isna().sum())} labelled items are not in the key")
    groups = {g: score_group(rows[rows["group"] == g], "", PREFIX, confidence, bar) for g in GROUPS}
    groups["all"] = score_group(rows, "", PREFIX, confidence, bar)
    assert set(groups) == set(GROUPS) | {"all"}
    return {"confidence": confidence, "bar": bar, "groups": groups}


def human_ceiling(a: pd.DataFrame, b: pd.DataFrame, key: pd.DataFrame, confidence: float = CONFIDENCE) -> Dict:
    """The same agreement numbers between two labellers (a as reference)."""
    renamed = b[["item_id", *QUESTIONS]].rename(columns={q: f"b_{q}" for q in QUESTIONS})
    rows = a.merge(renamed, on="item_id", how="inner", validate="one_to_one").merge(
        key[["item_id", "group"]], on="item_id", how="left", validate="one_to_one")
    out = {g: score_group(rows[rows["group"] == g], "", "b_", confidence, 1.0) for g in GROUPS}
    out["all"] = score_group(rows, "", "b_", confidence, 1.0)
    for g in out.values():
        g.pop("hand_to_model")
    return out

# ============================================================
# __main__
# ============================================================


if __name__ == "__main__":

    parser = argparse.ArgumentParser(prog="crab vlm score", description=__doc__.split("\n\n")[0])

    # ----- required -----
    parser.add_argument("--calls", type=Path, required=True, help="vlm_calls.parquet from crab vlm call")
    parser.add_argument("--key", type=Path, required=True, help="the sample's _key/KEY.csv")
    parser.add_argument("--labels", type=Path, action="append", required=True,
                        help="a labeller's labels CSV (repeat for a second labeller)")
    parser.add_argument("--out", type=Path, required=True, help="output JSON")

    # ----- optional -----
    parser.add_argument("--bar", type=float, default=BAR, help="lower bound not_crab precision must reach")
    parser.add_argument("--confidence", type=float, default=CONFIDENCE)

    args = parser.parse_args()

    # =========================================================
    # SCORE
    # =========================================================
    calls = pd.read_parquet(args.calls)
    key = pd.read_csv(args.key, dtype={"item_id": str})
    tables = [read_labels(p) for p in args.labels]
    report: Dict[str, object] = {
        "calls": str(args.calls), "models": sorted(set(calls["vlm_model"])),
        "labellers": {str(p): score(t, calls, key, args.confidence, args.bar) for p, t in zip(args.labels, tables)}}
    if len(tables) >= 2:
        report["human_ceiling"] = human_ceiling(tables[0], tables[1], key, args.confidence)
    handed: List[str] = sorted({g for r in report["labellers"].values()  # type: ignore[attr-defined]
                                for g, s in r["groups"].items() if s["hand_to_model"]})
    report["groups_handed_to_model"] = handed
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    print(f"scored {len(calls)} calls against {len(tables)} labeller(s); groups handed to the model: "
          f"{handed or 'none'}", flush=True)
