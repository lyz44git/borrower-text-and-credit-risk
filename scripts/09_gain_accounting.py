"""Exploratory, added after the description-window results (design/deviations.md): where the content gain sits.
Uses the saved test predictions of scripts/04_description_window.py (mean over seeds); nothing is refitted.

1. The AUC gain of the content score (D2 over the previous layer) split exactly over the four kinds of
   default / non-default pairs: both wrote a description, only the defaulter did, only the non-defaulter did,
   neither did. AUC = sum over kinds of (share of pairs) x (share of pairs ranked correctly).
2. The same gain split over pairs in the same sub-grade and pairs in different sub-grades.
3. Test months before and after 2012-11, when the platform replaced its grading model (LendingClub, Form 10-K for
   the nine months to 2012-12-31, "Minimum Credit Criteria and Underwriting"): AUC of the grade alone and of B+G,
   and the content gain. 2012-11 itself is left out.

4. Default rates and mean predicted default, by split and by whether a description was written (fit-month
   predictions are in-sample and are reported only for completeness).

    python3 scripts/09_gain_accounting.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from btcr.sample import check_plan  # noqa: E402

NEW, OLD = "p_B+G+J+D0+D1+D2", "p_B+G+J+D0+D1"


def wins(score, pos, neg):
    """Number of (pos, neg) pairs ranked correctly, ties counted one half."""
    if pos.sum() == 0 or neg.sum() == 0:
        return 0.0
    s = np.concatenate([score[pos], score[neg]])
    r = rankdata(s)
    n1 = int(pos.sum())
    return float(r[:n1].sum() - n1 * (n1 + 1) / 2)


def auc(score, y, rows=None):
    rows = np.ones(len(y), bool) if rows is None else rows
    pos, neg = rows & (y == 1), rows & (y == 0)
    return wins(score, pos, neg) / (pos.sum() * neg.sum())


def main():
    plan = check_plan()
    p = pd.read_parquet(ROOT / "data" / "predictions_description.parquet")
    levels = {}
    for split in ("fit", "test"):
        for flag, name in ((1, "wrote a description"), (0, "did not")):
            q = p[(p["split_desc"] == split) & (p["has_description"] == flag)]
            levels[f"{split}, {name}"] = {"loans": int(len(q)), "default_rate": float(q["default"].mean()),
                                          "predicted_previous_layer": float(q[OLD].mean()),
                                          "predicted_with_content": float(q[NEW].mean())}
    p = p[p["split_desc"] == "test"].merge(
        pd.read_parquet(ROOT / "data" / "sample.parquet", columns=["id", "sub_grade"]), on="id")
    y = p["default"].to_numpy()
    has = p["has_description"].to_numpy() == 1
    new, old = p[NEW].to_numpy(), p[OLD].to_numpy()
    pos, neg = y == 1, y == 0
    pairs = pos.sum() * neg.sum()
    res = {"plan_sha256": plan, "test_loans": int(len(p)), "defaults": int(pos.sum()),
           "auc_previous_layer": auc(old, y), "auc_with_content": auc(new, y),
           "gain": auc(new, y) - auc(old, y), "levels": levels}

    kinds = {"both wrote": (has, has), "only the defaulter wrote": (has, ~has),
             "only the non-defaulter wrote": (~has, has), "neither wrote": (~has, ~has)}
    by_kind = {}
    for name, (a, b) in kinds.items():
        pa, nb = pos & a, neg & b
        n = pa.sum() * nb.sum()
        w0, w1 = wins(old, pa, nb), wins(new, pa, nb)
        by_kind[name] = {"share_of_pairs": float(n / pairs), "ranked_correctly_previous": w0 / n,
                         "ranked_correctly_with_content": w1 / n, "contribution_to_gain": float((w1 - w0) / pairs)}
    res["by_who_wrote"] = by_kind
    assert abs(sum(v["contribution_to_gain"] for v in by_kind.values()) - res["gain"]) < 1e-12

    same_n = same_0 = same_1 = 0.0
    for g in np.unique(p["sub_grade"]):
        m = (p["sub_grade"] == g).to_numpy()
        same_n += (pos & m).sum() * (neg & m).sum()
        same_0 += wins(old, pos & m, neg & m)
        same_1 += wins(new, pos & m, neg & m)
    all_0, all_1 = wins(old, pos, neg), wins(new, pos, neg)
    res["by_sub_grade"] = {
        "same sub-grade": {"share_of_pairs": float(same_n / pairs), "ranked_correctly_previous": same_0 / same_n,
                           "ranked_correctly_with_content": same_1 / same_n,
                           "contribution_to_gain": float((same_1 - same_0) / pairs)},
        "different sub-grades": {"share_of_pairs": float(1 - same_n / pairs),
                                 "ranked_correctly_previous": (all_0 - same_0) / (pairs - same_n),
                                 "ranked_correctly_with_content": (all_1 - same_1) / (pairs - same_n),
                                 "contribution_to_gain": float(((all_1 - same_1) - (all_0 - same_0)) / pairs)}}

    month = p["month"].to_numpy()
    periods = {"2012-08 to 2012-10 (old grading model)": month <= "2012-10",
               "2012-12 to 2014-03 (new grading model)": month >= "2012-12"}
    res["by_grading_model"] = {}
    for name, m in periods.items():
        res["by_grading_model"][name] = {
            "loans": int(m.sum()), "defaults": int((m & pos).sum()),
            "share_with_description": float(has[m].mean()),
            "auc_grade_alone": auc(p["p_G"].to_numpy(), y, m), "auc_B+G": auc(p["p_B+G"].to_numpy(), y, m),
            "content_gain_all_loans": auc(new, y, m) - auc(old, y, m),
            "content_gain_loans_with_description": auc(new, y, m & has) - auc(old, y, m & has),
            "loans_with_description": int((m & has).sum()), "defaults_with_description": int((m & has & pos).sum())}

    out = ROOT / "reports" / "gain_accounting"
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
