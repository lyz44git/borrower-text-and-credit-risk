"""Exploratory, added after the main-window results (design/deviations.md): the job-title field held the employer's
name up to 2013-09 and the occupation from 2013-10, so the main-window score was fitted on employer names and applied
to occupations. Here the same layers are refitted on occupations only: fit 2013-10 to 2014-09, validation 2014-10 to
2014-12, test 2015. Same models, placebo, bootstrap and decision measures as scripts/03_main_window.py.

    python3 scripts/06_occupation_window.py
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
WINDOW = {"fit": ("2013-10", "2014-09"), "valid": ("2014-10", "2014-12"), "test": ("2015-01", "2015-12")}
LAYERS = {"B+G": [], "B+G+J": ["job_title_score"], "B+G+J placebo": ["job_title_score_placebo"]}


def main():
    plan = check_plan()
    d = pd.read_parquet(ROOT / "data" / "sample.parquet")
    d["split"] = "none"
    for k, (a, b) in WINDOW.items():
        d.loc[d["month"].between(a, b), "split"] = k
    d = d[d["split"] != "none"].reset_index(drop=True)
    d["sub_grade_code"] = M.grade_code(d["sub_grade"])
    y, split = d["default"].to_numpy(), d["split"].to_numpy()
    rng = np.random.default_rng(0)
    d["job_title_score"] = M.cross_fit_text(d["job_title"], y, split, d["month"])
    shuffled = M.shuffle_within(d["job_title"].to_numpy(dtype=object), [split, d["month"], d["sub_grade"]], rng)
    d["job_title_score_placebo"] = M.cross_fit_text(shuffled, y, split, d["month"])

    pred, trees = {}, {}
    for name, extra in LAYERS.items():
        X = M.frame(d, extra, grade=True)
        pred[name], trees[name] = [], []
        for s in SEEDS:
            m = M.fit_lgb(X, y, split, seed=s)
            pred[name].append(M.predict_lgb(m, X))
            trees[name].append(int(m.best_iteration))
        print(name, trees[name], flush=True)
    pred["G"] = [M.fit_grade_only(d["sub_grade"], y, split)]

    te = split == "test"
    T = Clustered(y[te], d.loc[te, "addr_state"].to_numpy())
    auc = {k: T.auc([p[te] for p in v]) for k, v in pred.items()}
    gain = interval(auc["B+G+J"][0] - auc["B+G"][0], auc["B+G+J"][1] - auc["B+G"][1])
    plac = interval(auc["B+G+J placebo"][0] - auc["B+G"][0], auc["B+G+J placebo"][1] - auc["B+G"][1])
    net = interval(auc["B+G+J"][0] - auc["B+G+J placebo"][0], auc["B+G+J"][1] - auc["B+G+J placebo"][1])
    res = {"plan_sha256": plan, "exploratory": True, "window": WINDOW,
           "loans": {k: int((split == k).sum()) for k in WINDOW}, "trees": trees,
           "auc_test": {k: interval(*v) for k, v in auc.items()},
           "B+G+J minus B+G": gain, "B+G+J placebo minus B+G": plac, "gain_minus_placebo_gain": net,
           "passes_rule": bool(gain["ci95"][0] > 0 and net["ci95"][0] > 0),
           "other_test_measures": {k: other_measures(np.mean(pred[k], axis=0)[te], y[te]) for k in ["B+G", "B+G+J"]}}

    hist = d["credit_history_months"].to_numpy()
    cut = float(np.nanquantile(hist[split == "fit"], 0.20))
    short = hist[te] < cut
    yr = d.loc[te, "year"].to_numpy()
    drng = np.random.default_rng(1)
    flags = {k: M.declined(np.mean(pred[k], axis=0)[te], yr, drng) for k in LAYERS}
    res["decision"] = {"short_history_cutoff_months": cut, "short_history_test_loans": int(short.sum())}
    for a in ["B+G+J", "B+G+J placebo"]:
        for label, rows in [("all", None), ("short_history", short)]:
            res["decision"][f"{a} vs B+G, {label}"] = T.defaults_avoided(flags[a], flags["B+G"], rows)
    js, month = d["job_title_score"].to_numpy(), d["month"].to_numpy()
    res["psi_job_title_score_by_quarter"] = {
        q: psi(js[split == "fit"], js[pd.PeriodIndex(month, freq="M").asfreq("Q").astype(str) == q])
        for q in sorted(set(pd.PeriodIndex(month, freq="M").asfreq("Q").astype(str)))}

    out = ROOT / "reports" / "occupation"
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: res[k] for k in ["loans", "auc_test", "B+G+J minus B+G", "B+G+J placebo minus B+G",
                                          "gain_minus_placebo_gain", "passes_rule"]}, indent=1))


if __name__ == "__main__":
    main()
