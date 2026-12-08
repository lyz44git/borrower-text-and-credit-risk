"""Questions 1, 2 and 5 on the main window (fit 2007-06 to 2012-12, validation 2013, test 2014-2015).

Layers: G (sub-grade alone), B (bureau and application), B+G, B+G+J (job-title score), and the placebo B+G+J with
job titles swapped within issue month x sub-grade x split. LightGBM with seeds 0-4 (AUCs are the mean over seeds,
also inside each bootstrap draw); logistic benchmark for B, B+G, B+G+J. 1,000 state-clustered bootstrap draws.

    python3 scripts/03_main_window.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from btcr import models as M  # noqa: E402
from btcr.evaluate import Clustered, interval, other_measures, psi  # noqa: E402
from btcr.sample import check_plan  # noqa: E402

SEEDS = range(5)
LAYERS = {"B": ([], False), "B+G": ([], True), "B+G+J": (["job_title_score"], True),
          "B+G+J placebo": (["job_title_score_placebo"], True)}
STEPS = [("B+G", "B"), ("B", "G"), ("B+G", "G"), ("B+G+J", "B+G"), ("B+G+J placebo", "B+G")]


def main():
    plan = check_plan()
    d = pd.read_parquet(ROOT / "data" / "sample.parquet")
    d = d[d["split_main"] != "none"].reset_index(drop=True)
    d["sub_grade_code"] = M.grade_code(d["sub_grade"])
    y, split = d["default"].to_numpy(), d["split_main"].to_numpy()
    rng = np.random.default_rng(0)

    # text scores: real and placebo job titles
    d["job_title_score"] = M.cross_fit_text(d["job_title"], y, split, d["month"])
    placebo_titles = M.shuffle_within(d["job_title"].to_numpy(dtype=object), [split, d["month"], d["sub_grade"]], rng)
    d["job_title_score_placebo"] = M.cross_fit_text(placebo_titles, y, split, d["month"])

    pred, trees = {}, {}
    for name, (extra, grade) in LAYERS.items():
        X = M.frame(d, extra, grade)
        pred[name], trees[name] = [], []
        for s in SEEDS:
            m = M.fit_lgb(X, y, split, seed=s)
            pred[name].append(M.predict_lgb(m, X))
            trees[name].append(int(m.best_iteration))
        print(name, trees[name], flush=True)
    pred["G"] = [M.fit_grade_only(d["sub_grade"], y, split)]
    pred.update({f"{k} (logistic)": [M.fit_logistic(d, y, split, extra, grade)]
                 for k, (extra, grade) in LAYERS.items() if k != "B+G+J placebo"})

    te = split == "test"
    T = Clustered(y[te], d.loc[te, "addr_state"].to_numpy())
    auc = {k: T.auc([p[te] for p in v]) for k, v in pred.items()}
    res = {"plan_sha256": plan, "loans": {k: int((split == k).sum()) for k in ["fit", "valid", "test"]},
           "trees": trees, "auc_test": {k: interval(*v) for k, v in auc.items()}}
    res["gains"] = {f"{a} minus {b}": interval(auc[a][0] - auc[b][0], auc[a][1] - auc[b][1]) for a, b in STEPS}
    gain = interval(auc["B+G+J"][0] - auc["B+G"][0], auc["B+G+J"][1] - auc["B+G"][1])
    net = interval(auc["B+G+J"][0] - auc["B+G+J placebo"][0], auc["B+G+J"][1] - auc["B+G+J placebo"][1])
    res["rule_job_title"] = {"gain": gain, "gain_minus_placebo_gain": net,
                             "passes": bool(gain["ci95"][0] > 0 and net["ci95"][0] > 0)}
    res["other_test_measures"] = {k: other_measures(np.mean(pred[k], axis=0)[te], y[te])
                                  for k in ["G", "B", "B+G", "B+G+J"]}

    # decisions: decline the riskiest 10% within each test year (mean prediction over seeds)
    hist = d["credit_history_months"].to_numpy()
    cut = float(np.nanquantile(hist[split == "fit"], 0.20))
    short = hist[te] < cut
    yr = d.loc[te, "year"].to_numpy()
    drng = np.random.default_rng(1)
    flags = {k: M.declined(np.mean(pred[k], axis=0)[te], yr, drng) for k in ["G", "B+G", "B+G+J", "B+G+J placebo"]}
    res["decision"] = {"short_history_cutoff_months": cut, "short_history_test_loans": int(short.sum())}
    for a, b in [("B+G+J", "B+G"), ("B+G+J placebo", "B+G"), ("B+G", "G")]:
        for label, rows in [("all", None), ("short_history", short)]:
            res["decision"][f"{a} vs {b}, {label}"] = T.defaults_avoided(flags[a], flags[b], rows)

    # monitoring: PSI of the job-title score by issue year against the fit sample
    js, years = d["job_title_score"].to_numpy(), d["year"].to_numpy()
    res["psi_job_title_score"] = {int(v): psi(js[split == "fit"], js[years == v]) for v in sorted(np.unique(years))}

    out = ROOT / "reports" / "main"
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=2))
    keep = d[["id", "month", "year", "addr_state", "default", "split_main"]].copy()
    for k in ["G", "B", "B+G", "B+G+J", "B+G+J placebo"]:
        keep[f"p_{k}"] = np.mean(pred[k], axis=0)
    keep["job_title_score"] = d["job_title_score"]
    keep.to_parquet(ROOT / "data" / "predictions_main.parquet", index=False)
    print(json.dumps({k: res[k] for k in ["auc_test", "gains", "rule_job_title"]}, indent=1))


if __name__ == "__main__":
    main()
