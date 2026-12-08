"""Second implementation: B+G and B+G+J refitted in H2O gradient boosting on the main-window splits, with the same
job-title score (from scripts/03_main_window.py). Needs Java 17 (JAVA_HOME) and h2o 3.46.0.9; release 3.48.0.1
asks for a licence key at start-up.

    JAVA_HOME=/opt/homebrew/opt/openjdk@17 python3 scripts/05_h2o.py
"""
import json
import sys
from pathlib import Path

import h2o
import numpy as np
import pandas as pd
from h2o.estimators import H2OGradientBoostingEstimator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from btcr import models as M  # noqa: E402
from btcr.columns import BUREAU_APPLICATION, CATEGORICAL, check_features  # noqa: E402
from btcr.evaluate import Clustered, interval  # noqa: E402
from btcr.sample import check_plan  # noqa: E402

SETTINGS = dict(ntrees=5000, learn_rate=0.05, max_depth=5, min_rows=200, sample_rate=0.8,
                col_sample_rate_per_tree=0.8, stopping_metric="logloss", stopping_rounds=10, stopping_tolerance=0,
                score_tree_interval=10, seed=0)


def main():
    plan = check_plan()
    d = pd.read_parquet(ROOT / "data" / "sample.parquet")
    d = d[d["split_main"] != "none"].reset_index(drop=True)
    p = pd.read_parquet(ROOT / "data" / "predictions_main.parquet")
    d = d.merge(p[["id", "job_title_score", "p_B+G", "p_B+G+J"]], on="id", how="left", validate="1:1")
    d["sub_grade_code"] = M.grade_code(d["sub_grade"])
    split = d["split_main"].to_numpy()

    h2o.init(nthreads=-1, max_mem_size="6G")
    h2o.no_progress()
    cols = list(BUREAU_APPLICATION) + ["sub_grade_code", "job_title_score", "default"]
    types = {c: ("enum" if c in CATEGORICAL + ["default"] else "numeric") for c in cols}
    frames = {k: h2o.H2OFrame(d.loc[split == k, cols], column_types=types) for k in ["fit", "valid", "test"]}

    layers = {"B+G": list(BUREAU_APPLICATION) + ["sub_grade_code"],
              "B+G+J": list(BUREAU_APPLICATION) + ["sub_grade_code", "job_title_score"]}
    te = split == "test"
    y = d.loc[te, "default"].to_numpy()
    T = Clustered(y, d.loc[te, "addr_state"].to_numpy())
    scores, trees = {}, {}
    for name, x in layers.items():
        check_features([c for c in x if c != "sub_grade_code"])
        gbm = H2OGradientBoostingEstimator(**SETTINGS)
        gbm.train(x=x, y="default", training_frame=frames["fit"], validation_frame=frames["valid"])
        scores[name] = gbm.predict(frames["test"])["p1"].as_data_frame(use_multi_thread=True)["p1"].to_numpy()
        trees[name] = int(gbm.summary()["number_of_trees"][0])
    h2o.cluster().shutdown()

    auc = {f"{k} (H2O)": T.auc([v]) for k, v in scores.items()}
    auc.update({f"{k} (LightGBM, predictions averaged over seeds 0-4)": T.auc([d.loc[te, f"p_{k}"].to_numpy()])
                for k in layers})
    a, b = auc["B+G+J (H2O)"], auc["B+G (H2O)"]
    res = {"plan_sha256": plan, "h2o_version": h2o.__version__, "settings": SETTINGS, "trees": trees,
           "test_loans": int(te.sum()), "auc_test": {k: interval(*v) for k, v in auc.items()},
           "B+G+J minus B+G (H2O)": interval(a[0] - b[0], a[1] - b[1]),
           "rank_correlation_with_lightgbm": {
               k: float(pd.Series(scores[k]).corr(pd.Series(d.loc[te, f"p_{k}"].to_numpy()), method="spearman"))
               for k in layers}}
    out = ROOT / "reports" / "h2o"
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
