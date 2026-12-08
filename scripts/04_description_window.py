"""Questions 3, 4 and 5 on the description window (issue months up to M* = 2014-03, split 60/15/25 in time order)
and question 6 on the loans issued after M*.

Layers, nested: B+G, B+G+J, +D0 (has description, log words, "added on" stamps), +D1 (DistilBERT SST-2 sentiment),
+D2 (description TF-IDF score). Placebos: D1 and D2 with the description swapped with that of another loan with a
description from the same issue month, sub-grade and split. Secondary: D1 with the VADER score. LightGBM seeds 0-4;
logistic benchmark; 1,000 state-clustered bootstrap draws.

    python3 scripts/04_description_window.py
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
from btcr.sample import M_STAR, check_plan  # noqa: E402

SEEDS = range(5)
D0 = ["has_description", "log_words", "added_on_stamps"]
LAYERS = {
    "B+G": [],
    "B+G+J": ["job_title_score"],
    "B+G+J+D0": ["job_title_score"] + D0,
    "B+G+J+D0+D1": ["job_title_score"] + D0 + ["sentiment_sst2"],
    "B+G+J+D0+D1+D2": ["job_title_score"] + D0 + ["sentiment_sst2", "description_score"],
    "B+G+J+D0+D1 placebo": ["job_title_score"] + D0 + ["sentiment_sst2_placebo"],
    "B+G+J+D0+D1+D2 placebo": ["job_title_score"] + D0 + ["sentiment_sst2", "description_score_placebo"],
    "B+G+J+D0+D1 (VADER)": ["job_title_score"] + D0 + ["sentiment_vader"],
}
STEPS = [("B+G+J", "B+G"), ("B+G+J+D0", "B+G+J"), ("B+G+J+D0+D1", "B+G+J+D0"), ("B+G+J+D0+D1+D2", "B+G+J+D0+D1"),
         ("B+G+J+D0+D1 placebo", "B+G+J+D0"), ("B+G+J+D0+D1+D2 placebo", "B+G+J+D0+D1"),
         ("B+G+J+D0+D1 (VADER)", "B+G+J+D0")]
RULES = {"D1 (sentiment)": ("B+G+J+D0+D1", "B+G+J+D0+D1 placebo", "B+G+J+D0"),
         "D2 (content)": ("B+G+J+D0+D1+D2", "B+G+J+D0+D1+D2 placebo", "B+G+J+D0+D1")}


def main():
    plan = check_plan()
    d = pd.read_parquet(ROOT / "data" / "sample.parquet")
    d = d.merge(pd.read_parquet(ROOT / "data" / "sentiment.parquet"), on="id", how="left")
    d = d[d["split_desc"] != "none"].reset_index(drop=True)
    assert (d.loc[d["split_desc"] == "after", "month"] > M_STAR).all()
    d["sub_grade_code"] = M.grade_code(d["sub_grade"])
    d["has_description"] = d["has_description"].astype(float)
    d["added_on_stamps"] = d["added_on_stamps"].astype(float)
    y, split = d["default"].to_numpy(), d["split_desc"].to_numpy()
    has = d["has_description"].to_numpy() == 1
    rng = np.random.default_rng(0)
    keys = [split, d["month"].to_numpy(), d["sub_grade"].to_numpy()]

    d["job_title_score"] = M.cross_fit_text(d["job_title"], y, split, d["month"])
    d["description_score"] = M.cross_fit_text(d["description"], y, split, d["month"], ngram=(1, 2), use=has)
    d["sentiment_sst2_placebo"] = M.shuffle_within(d["sentiment_sst2"].to_numpy(float), keys, rng, eligible=has)
    shuffled = M.shuffle_within(d["description"].to_numpy(dtype=object), keys, rng, eligible=has)
    d["description_score_placebo"] = M.cross_fit_text(shuffled, y, split, d["month"], ngram=(1, 2), use=has)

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
    logit = {f"{k} (logistic)": [M.fit_logistic(d, y, split, LAYERS[k], True)]
             for k in ["B+G", "B+G+J", "B+G+J+D0", "B+G+J+D0+D1", "B+G+J+D0+D1+D2"]}
    pred.update(logit)

    res = {"plan_sha256": plan, "m_star": M_STAR,
           "loans": {k: int((split == k).sum()) for k in ["fit", "valid", "test", "after"]},
           "months": {k: [d.loc[split == k, "month"].min(), d.loc[split == k, "month"].max()]
                      for k in ["fit", "valid", "test", "after"]},
           "share_with_description": {k: float(has[split == k].mean()) for k in ["fit", "valid", "test", "after"]},
           "trees": trees}

    # questions 3 and 4 on the description-window test months
    te = split == "test"
    T = Clustered(y[te], d.loc[te, "addr_state"].to_numpy())
    auc = {k: T.auc([p[te] for p in v]) for k, v in pred.items()}
    res["auc_test"] = {k: interval(*v) for k, v in auc.items()}
    res["gains"] = {f"{a} minus {b}": interval(auc[a][0] - auc[b][0], auc[a][1] - auc[b][1]) for a, b in STEPS}
    res["rules"] = {}
    for label, (real, placebo, base) in RULES.items():
        g, gd = auc[real][0] - auc[base][0], auc[real][1] - auc[base][1]
        h, hd = auc[placebo][0] - auc[base][0], auc[placebo][1] - auc[base][1]
        gain, net = interval(g, gd), interval(g - h, gd - hd)
        res["rules"][label] = {"gain": gain, "gain_minus_placebo_gain": net,
                               "passes": bool(gain["ci95"][0] > 0 and net["ci95"][0] > 0)}
    # the same gains among test loans that have a description
    td = te & has
    Td = Clustered(y[td], d.loc[td, "addr_state"].to_numpy())
    auc_d = {k: Td.auc([p[td] for p in pred[k]]) for k in LAYERS}
    res["gains_loans_with_description"] = {
        f"{a} minus {b}": interval(auc_d[a][0] - auc_d[b][0], auc_d[a][1] - auc_d[b][1]) for a, b in STEPS}
    res["other_test_measures"] = {k: other_measures(np.mean(pred[k], axis=0)[te], y[te])
                                  for k in ["G", "B+G", "B+G+J", "B+G+J+D0", "B+G+J+D0+D1", "B+G+J+D0+D1+D2"]}

    # question 5 in this window: decline the riskiest 10% within each test year
    hist = d["credit_history_months"].to_numpy()
    cut = float(np.nanquantile(hist[split == "fit"], 0.20))
    short = hist[te] < cut
    yr = d.loc[te, "year"].to_numpy()
    drng = np.random.default_rng(1)
    flags = {k: M.declined(np.mean(pred[k], axis=0)[te], yr, drng) for k in LAYERS}
    res["decision"] = {"short_history_cutoff_months": cut, "short_history_test_loans": int(short.sum())}
    for a, b in STEPS:
        for label, rows in [("all", None), ("short_history", short)]:
            res["decision"][f"{a} vs {b}, {label}"] = T.defaults_avoided(flags[a], flags[b], rows)

    # question 6: the loans issued after M*, when the description is no longer collected
    af = split == "after"
    A = Clustered(y[af], d.loc[af, "addr_state"].to_numpy())
    desc_layers = ["B+G+J+D0", "B+G+J+D0+D1", "B+G+J+D0+D1+D2"]
    best = max(desc_layers, key=lambda k: auc[k][0])
    auc_a = {k: A.auc([p[af] for p in pred[k]]) for k in ["B+G", "B+G+J", best]}
    q6 = {"best_description_model": best, "loans": int(af.sum()), "share_with_description": float(has[af].mean()),
          "auc": {k: interval(*v) for k, v in auc_a.items()},
          f"{best} minus B+G+J": interval(auc_a[best][0] - auc_a["B+G+J"][0], auc_a[best][1] - auc_a["B+G+J"][1]),
          "B+G+J minus B+G": interval(auc_a["B+G+J"][0] - auc_a["B+G"][0], auc_a["B+G+J"][1] - auc_a["B+G"][1]),
          "description_window_test_auc": {k: res["auc_test"][k] for k in ["B+G", "B+G+J", best]}}
    main_pred = ROOT / "data" / "predictions_main.parquet"
    if main_pred.exists():  # reference: the main-window models (fitted to 2012, validated on 2013) on the same loans
        mp = d.loc[af, ["id"]].merge(pd.read_parquet(main_pred), on="id", how="left")
        q6["main_window_models_same_loans"] = {k: interval(*A.auc([mp[f"p_{k}"].to_numpy()]))
                                               for k in ["B+G", "B+G+J"]}
    res["interruption"] = q6

    # monitoring: population stability index of each text feature by issue year against the fit months
    fit = split == "fit"
    res["psi_by_year"] = {
        f: {int(v): psi(d.loc[fit, f], d.loc[d["year"] == v, f]) for v in sorted(d["year"].unique())}
        for f in ["job_title_score", "log_words", "sentiment_sst2", "description_score"]}
    res["share_with_description_by_year"] = {int(k): round(float(v), 4)
                                             for k, v in d.groupby("year")["has_description"].mean().items()}

    out = ROOT / "reports" / "description"
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=2, default=str))
    keep = d[["id", "month", "year", "addr_state", "default", "split_desc", "has_description"]].copy()
    for k in ["G", "B+G", "B+G+J", "B+G+J+D0", "B+G+J+D0+D1", "B+G+J+D0+D1+D2"]:
        keep[f"p_{k}"] = np.mean(pred[k], axis=0)
    keep.to_parquet(ROOT / "data" / "predictions_description.parquet", index=False)
    print(json.dumps({k: res[k] for k in ["auc_test", "gains", "rules", "interruption"]}, indent=1))


if __name__ == "__main__":
    main()
