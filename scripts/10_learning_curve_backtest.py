"""Exploratory, added after the description-window results (design/deviations.md). Two questions about the content
score (TF-IDF of the description, as layer D2), asked on loans that have a description:

A. Fit-sample size or time? One fixed test set (loans issued 2013-04 to 2014-03). Fit samples: the plan's early
   loans (issued to 2011-06); the same number drawn from 2012; everything issued to 2012-12; and random draws of
   5,000 to 30,000 from everything issued to 2012-12 (three draws each).
B. What could a lender have run at the time? Each test quarter from 2012Q3 to 2014Q1 is scored by a model fitted on
   (i) every loan issued before the quarter, whose outcome was mostly not yet known, or (ii) only loans issued at
   least 40 months before the quarter starts (36-month term plus four months for a charge-off), whose outcome was
   known. Predictions are pooled over the seven quarters.

In every fit sample a random 15% is held out for early stopping; the text score is cross-fitted on the rest
(5 folds by issue month) and scores the validation and test loans with a model fitted on all of the rest. Gains are
paired on the same test loans, LightGBM seeds 0-2, 1,000 state-clustered bootstrap draws.

    python3 scripts/10_learning_curve_backtest.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from btcr import models as M  # noqa: E402
from btcr.columns import BUREAU_APPLICATION, CATEGORICAL  # noqa: E402
from btcr.evaluate import Clustered, interval  # noqa: E402
from btcr.sample import check_plan  # noqa: E402

SEEDS = range(3)
BASES = {"B": list(BUREAU_APPLICATION), "B+G": list(BUREAU_APPLICATION) + ["sub_grade_code"]}
LAG = 40  # months from issue until the outcome of a 36-month loan is known


def months_between(a, b):
    """Whole months from period string a to period string b."""
    pa, pb = pd.Period(a, "M"), pd.Period(b, "M")
    return (pb - pa).n


def frame(d, cols):
    X = d[cols].copy()
    for c in cols:
        if c in CATEGORICAL:
            X[c] = X[c].astype("category")
    return X


def fit_and_score(d, train_idx, test_idx, rng):
    """Fit on `train_idx` (15% of it held out for early stopping), score `test_idx`. Returns, per baseline, the
    seed predictions without and with the text score, and the text score itself on the test loans."""
    rows = np.concatenate([train_idx, test_idx])
    sub = d.loc[rows].reset_index(drop=True)
    n_tr = len(train_idx)
    split = np.full(len(sub), "test", dtype=object)
    val = rng.random(n_tr) < 0.15
    split[:n_tr] = np.where(val, "valid", "fit")
    y = sub["default"].to_numpy()
    sub["text"] = M.cross_fit_text(sub["description"], y, split, sub["month"], ngram=(1, 2))
    te = split == "test"
    out = {"text": sub.loc[te, "text"].to_numpy()}
    for name, cols in BASES.items():
        for tag, cc in [("without", cols), ("with", cols + ["text"])]:
            X = frame(sub, cc)
            out[(name, tag)] = [M.predict_lgb(M.fit_lgb(X, y, split, seed=s), X[te]) for s in SEEDS]
    return out


def measure(boot, scored):
    res = {"text_alone_auc": boot.auc([scored["text"]])[0]}
    for name in BASES:
        a0, d0 = boot.auc(scored[(name, "without")])
        a1, d1 = boot.auc(scored[(name, "with")])
        res[name] = {"without_text": interval(a0, d0), "with_text": interval(a1, d1), "gain": interval(a1 - a0, d1 - d0)}
    return res


def main():
    plan = check_plan()
    d = pd.read_parquet(ROOT / "data" / "sample.parquet")
    d = d[(d["month"] <= "2014-03") & (d["has_description"] == 1)].reset_index(drop=True)
    d["sub_grade_code"] = M.grade_code(d["sub_grade"])
    month = d["month"].to_numpy()
    rng = np.random.default_rng(0)
    res = {"plan_sha256": plan, "seeds": list(SEEDS), "outcome_lag_months": LAG}

    # ---------------------------------------------------------------- A. fixed test set
    test = np.flatnonzero((month >= "2013-04") & (month <= "2014-03"))
    boot = Clustered(d.loc[test, "default"].to_numpy(), d.loc[test, "addr_state"].to_numpy())
    early = np.flatnonzero(month <= "2011-06")
    pool = np.flatnonzero(month <= "2012-12")
    year2012 = np.flatnonzero((month >= "2012-01") & (month <= "2012-12"))
    arms = {"early: issued 2007-06 to 2011-06": early,
            "recent: same number drawn from 2012": rng.choice(year2012, len(early), replace=False),
            "all issued to 2012-12": pool}
    for n in [5000, 10000, len(early), 30000]:
        for k in range(3):
            arms[f"random {n} from all issued to 2012-12, draw {k + 1}"] = rng.choice(pool, n, replace=False)
    A = {"test_months": ["2013-04", "2014-03"], "test_loans": int(len(test)),
         "test_defaults": int(d.loc[test, "default"].sum()), "fit_samples": {}}
    for name, idx in arms.items():
        r = measure(boot, fit_and_score(d, np.sort(idx), test, rng))
        r["loans"] = int(len(idx))
        r["issue_months"] = [str(month[idx].min()), str(month[idx].max())]
        A["fit_samples"][name] = r
        print("A", name, len(idx), {b: round(r[b]["gain"]["estimate"], 4) for b in BASES}, flush=True)
    res["fixed_test_set"] = A

    # ---------------------------------------------------------------- B. backtest by quarter
    quarters = [("2012-07", "2012-09"), ("2012-10", "2012-12"), ("2013-01", "2013-03"), ("2013-04", "2013-06"),
                ("2013-07", "2013-09"), ("2013-10", "2013-12"), ("2014-01", "2014-03")]
    designs = {"every earlier loan": lambda q0: np.flatnonzero(month < q0),
               "outcome known at the time": lambda q0: np.flatnonzero(
                   np.array([months_between(m, q0) >= LAG for m in month]))}
    pooled = {k: {"idx": [], "text": [], **{(b, t): [[] for _ in SEEDS] for b in BASES for t in ("without", "with")}}
              for k in designs}
    B = {"quarters": {}}
    for q0, q1 in quarters:
        test_q = np.flatnonzero((month >= q0) & (month <= q1))
        B["quarters"][f"{q0} to {q1}"] = {"test_loans": int(len(test_q))}
        for dname, pick in designs.items():
            train = pick(q0)
            scored = fit_and_score(d, train, test_q, rng)
            P = pooled[dname]
            P["idx"].append(test_q)
            P["text"].append(scored["text"])
            for key in [(b, t) for b in BASES for t in ("without", "with")]:
                for s in range(len(SEEDS)):
                    P[key][s].append(scored[key][s])
            yq = d.loc[test_q, "default"].to_numpy()
            from sklearn.metrics import roc_auc_score
            point = {b: float(roc_auc_score(yq, np.mean(scored[(b, "with")], axis=0))
                              - roc_auc_score(yq, np.mean(scored[(b, "without")], axis=0))) for b in BASES}
            B["quarters"][f"{q0} to {q1}"][dname] = {
                "fit_loans": int(len(train)), "fit_issue_months": [str(month[train].min()), str(month[train].max())],
                "gain_point": point}
            print("B", q0, dname, len(train), {b: round(v, 4) for b, v in point.items()}, flush=True)
    all_idx = np.concatenate(pooled["every earlier loan"]["idx"])
    boot = Clustered(d.loc[all_idx, "default"].to_numpy(), d.loc[all_idx, "addr_state"].to_numpy())
    B["pooled_test_loans"] = int(len(all_idx))
    B["pooled"] = {}
    for dname, P in pooled.items():
        assert (np.concatenate(P["idx"]) == all_idx).all()
        scored = {"text": np.concatenate(P["text"])}
        for key in [(b, t) for b in BASES for t in ("without", "with")]:
            scored[key] = [np.concatenate(P[key][s]) for s in range(len(SEEDS))]
        B["pooled"][dname] = measure(boot, scored)
    res["backtest_by_quarter"] = B

    out = ROOT / "reports" / "learning_curve_backtest"
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1)[:6000])


if __name__ == "__main__":
    main()
