#!/usr/bin/env python3
"""Ad-hoc: summary tables for logs/female_gap_bridging_v001 (hold-out at horizon 30 + agreement)."""
import json
import sys
from pathlib import Path

import pandas as pd

R = Path("logs/female_gap_bridging_v001")
CAMS = ("Crab_Cam_2_2", "Crab_Cam_2_3")
ORDER = ("hand_male", "hand_female", "s1_male", "s1f")
GROUPS = {"1-10": (1, 2, 3, 5, 10), "15-30": (15, 20, 30), "45-60": (45, 60)}

out = {}
for fold in ("test", "all"):
    for cam in CAMS:
        d = pd.read_csv(R / "compare" / cam / fold / "comparison_by_gap.csv")
        d = d[d["max_gap"] == 30]
        for v in ORDER:
            dv = d[d["variant"] == v]
            row = {}
            for g, gaps in GROUPS.items():
                s = dv[dv["gap"].isin(gaps)][["planted", "recovered", "false_link"]].sum()
                row[f"recall_{g}"] = round(s["recovered"] / s["planted"], 3) if g != "45-60" else None
                row[f"false_{g}"] = int(s["false_link"])
                row[f"planted_{g}"] = int(s["planted"])
            s = dv[["planted", "recovered", "false_link", "flicker_planted", "flicker_spurious"]].sum()
            row["links"] = int(s["recovered"] + s["false_link"])
            row["precision"] = round(s["recovered"] / max(1, s["recovered"] + s["false_link"]), 4)
            row["flicker_spurious"] = f"{int(s['flicker_spurious'])}/{int(s['flicker_planted'])}"
            out[(fold, cam, v)] = row
t = pd.DataFrame(out).T
t.index.names = ["fold", "camera", "variant"]
print(t.to_string())
ag = {}
for cam in CAMS:
    a = json.load(open(R / "agreement" / f"{cam}.json"))
    for v in ORDER:
        r = a[v]
        mixed = sum(k for p, k in r["new"]["by_flags"].items()
                    if "male_overlap" in p and p != "male_overlap + male_overlap")
        ag[(cam, v)] = {"links": r["links"], "trajectories": r["trajectories"],
                        "spurious": r["status"].get("spurious", 0),
                        "fill_reproduced": f"{r['fill']['reproduced']}/{r['fill']['pilot']}",
                        "fill_contradicted": r["fill"]["contradicted"],
                        "burrow_reproduced": f"{r['burrow']['reproduced']}/{r['burrow']['pilot']}",
                        "new_links": r["new"]["links"], "new_mixed_male_overlap": mixed}
print(pd.DataFrame(ag).T.to_string())
if len(sys.argv) > 1:
    t.to_csv(Path(sys.argv[1]) / "holdout_h30.csv")
    pd.DataFrame(ag).T.to_csv(Path(sys.argv[1]) / "agreement.csv")
