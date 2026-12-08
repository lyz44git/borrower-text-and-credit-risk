"""Exploratory, added after the description-window results (design/deviations.md): how much of the distance between
this study's description gain and published ones comes from the design. On the loans of the description window that
have a description, the description score (the same TF-IDF model as layer D2) is added to three baselines under two
test designs:

    baselines   narrow: the eight application fields of Sanz-Guerrero and Arroyo (2024); B; B+G
    designs     out of time (the plan's split); random stratified 5-fold cross-validation

and, out of time, the gain over B+G by number of words written. Mean prediction of LightGBM seeds 0-2. Point
estimates only.

    python3 scripts/08_published_designs.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from btcr import models as M  # noqa: E402
from btcr.columns import BUREAU_APPLICATION, CATEGORICAL  # noqa: E402
from btcr.sample import check_plan  # noqa: E402

NARROW = ["loan_amnt", "log_annual_inc", "dti", "fico", "emp_length", "purpose", "home_ownership", "addr_state"]
BASES = {"narrow (8 application fields)": NARROW,
         "B (bureau and application)": list(BUREAU_APPLICATION),
         "B+G (adds the platform's sub-grade)": list(BUREAU_APPLICATION) + ["sub_grade_code"]}
SEEDS = range(3)
BANDS = [(1, 10), (10, 25), (25, 50), (50, 100), (100, 10000)]


def frame(d, cols):
    X = d[cols].copy()
    for c in cols:
        if c in CATEGORICAL:
            X[c] = X[c].astype("category")
    return X


def predict(d, y, cols, split, rows=slice(None)):
    X = frame(d, cols)
    return np.mean([M.predict_lgb(M.fit_lgb(X, y, split, seed=s), X.iloc[rows]) for s in SEEDS], axis=0)


def main():
    plan = check_plan()
    d = pd.read_parquet(ROOT / "data" / "sample.parquet")
    d = d[(d["split_desc"].isin(["fit", "valid", "test"])) & (d["has_description"] == 1)].reset_index(drop=True)
    d["sub_grade_code"] = M.grade_code(d["sub_grade"])
    y = d["default"].to_numpy()
    words = d["description"].str.split().str.len()
    res = {"plan_sha256": plan, "loans_with_description": int(len(d)), "default_rate": float(y.mean()),
           "words": {"mean": float(words.mean()), "median": float(words.median()),
                     "p25": float(words.quantile(.25)), "p75": float(words.quantile(.75)),
                     "share_under_10": float((words < 10).mean())},
           "words_median_by_year": {int(k): float(v) for k, v in words.groupby(d["year"]).median().items()}}

    # ---- out of time, the plan's split
    split = d["split_desc"].to_numpy()
    d["text"] = M.cross_fit_text(d["description"], y, split, d["month"], ngram=(1, 2))
    te = split == "test"
    oot = {"test_loans": int(te.sum()), "text_only_auc": float(roc_auc_score(y[te], d.loc[te, "text"]))}
    kept = {}
    for name, cols in BASES.items():
        p0, p1 = predict(d, y, cols, split), predict(d, y, cols + ["text"], split)
        kept[name] = (p0, p1)
        a0, a1 = roc_auc_score(y[te], p0[te]), roc_auc_score(y[te], p1[te])
        oot[name] = {"without_text": float(a0), "with_text": float(a1), "gain": float(a1 - a0)}
        print("out of time", name, oot[name], flush=True)
    res["out_of_time"] = oot

    # ---- random stratified 5-fold cross-validation over the same loans
    texts = d["description"].to_numpy(dtype=object)
    pred = {k: {"without": np.zeros(len(d)), "with": np.zeros(len(d))} for k in BASES}
    text_oof = np.zeros(len(d))
    rng = np.random.default_rng(0)
    for k, (tr, hold) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(d, y)):
        score = np.full(len(d), np.nan)
        # training rows get out-of-fold text scores (inner 5 folds); held-out rows are scored by the model fitted
        # on all training rows
        for a, b in StratifiedKFold(5, shuffle=True, random_state=1).split(tr, y[tr]):
            vec, clf = M._tfidf_logit(texts[tr[a]], y[tr[a]], (1, 2), 20)
            score[tr[b]] = clf.decision_function(vec.transform(texts[tr[b]]))
        vec, clf = M._tfidf_logit(texts[tr], y[tr], (1, 2), 20)
        score[hold] = clf.decision_function(vec.transform(texts[hold]))
        text_oof[hold] = score[hold]
        d["text_cv"] = score
        sp = np.full(len(d), "hold", dtype=object)
        val = rng.random(len(tr)) < 0.15
        sp[tr[~val]], sp[tr[val]] = "fit", "valid"
        for name, cols in BASES.items():
            pred[name]["without"][hold] = predict(d, y, cols, sp, hold)
            pred[name]["with"][hold] = predict(d, y, cols + ["text_cv"], sp, hold)
        print("random fold", k, flush=True)
    cv = {"text_only_auc": float(roc_auc_score(y, text_oof))}
    for name in BASES:
        a0, a1 = roc_auc_score(y, pred[name]["without"]), roc_auc_score(y, pred[name]["with"])
        cv[name] = {"without_text": float(a0), "with_text": float(a1), "gain": float(a1 - a0)}
    res["random_5_fold"] = cv

    # ---- out of time, gain over B+G by number of words written
    p0, p1 = kept["B+G (adds the platform's sub-grade)"]
    by = {}
    for lo, hi in BANDS:
        m = te & (words >= lo).to_numpy() & (words < hi).to_numpy()
        by[f"{lo}-{hi} words" if hi < 10000 else f"{lo}+ words"] = {
            "loans": int(m.sum()), "default_rate": float(y[m].mean()),
            "gain": float(roc_auc_score(y[m], p1[m]) - roc_auc_score(y[m], p0[m])),
            "text_only_auc": float(roc_auc_score(y[m], d.loc[m, "text"]))}
    res["by_length_out_of_time"] = by

    out = ROOT / "reports" / "published_designs"
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
