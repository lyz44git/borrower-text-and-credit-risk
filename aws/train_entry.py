"""SageMaker training job: the main-window layers B+G and B+G+J of scripts/03_main_window.py on the sample written by
the Spark processing job. Writes the test AUCs and split counts to the model directory (model.tar.gz).

Runs in the SageMaker scikit-learn container with requirements.txt; the btcr package is uploaded next to this file.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from btcr import models as M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan-sha256", default="")
    ap.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args()
    src = Path(os.environ.get("SM_CHANNEL_SAMPLE", "/opt/ml/input/data/sample"))
    out = Path(os.environ.get("SM_MODEL_DIR", "/opt/ml/model"))

    d = pd.read_parquet(src)                      # partitioned by year; the partition column comes back as category
    d["year"] = d["year"].astype(int)
    d = d.sort_values("id", key=lambda s: s.astype(np.int64)).reset_index(drop=True)
    counts = {"split_main": d["split_main"].value_counts().to_dict(),
              "split_desc": d["split_desc"].value_counts().to_dict(), "rows": len(d)}
    d = d[d["split_main"] != "none"].reset_index(drop=True)
    d["sub_grade_code"] = M.grade_code(d["sub_grade"])
    y, split = d["default"].to_numpy(), d["split_main"].to_numpy()
    d["job_title_score"] = M.cross_fit_text(d["job_title"], y, split, d["month"])

    te = split == "test"
    auc, trees = {}, {}
    for name, extra in {"B+G": [], "B+G+J": ["job_title_score"]}.items():
        X = M.frame(d, extra, grade=True)
        preds, trees[name] = [], []
        for s in range(a.seeds):
            m = M.fit_lgb(X, y, split, seed=s)
            preds.append(M.predict_lgb(m, X)[te])
            trees[name].append(int(m.best_iteration))
        auc[name] = float(np.mean([roc_auc_score(y[te], p) for p in preds]))
    res = {"plan_sha256": a.plan_sha256, "counts": counts, "trees": trees, "auc_test_mean_of_seeds": auc}
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
