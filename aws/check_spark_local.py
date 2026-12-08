"""Before the AWS run: build the sample with aws/spark_build_sample.py on local Spark and compare it, loan by loan and
column by column, with data/sample.parquet from the pandas build. Writes reports/aws/local_spark_check.json.

    JAVA_HOME=/opt/homebrew/opt/openjdk@17 python3 aws/check_spark_local.py <output directory for the Spark build>
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyspark
from pyspark.sql import SparkSession

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data_raw" / "accepted_2007_to_2018Q4.csv.gz"


def main(out):
    subprocess.run([sys.executable, str(ROOT / "aws" / "spark_build_sample.py"), str(RAW), out], check=True)
    spark = SparkSession.builder.config("spark.driver.memory", "6g").getOrCreate()
    b = spark.read.parquet(out).toPandas()      # read with Spark: Spark 4 writes Parquet statistics pyarrow 19 rejects
    spark.stop()
    a = pd.read_parquet(ROOT / "data" / "sample.parquet")
    b["year"] = b["year"].astype(int)
    res = {"spark_version": pyspark.__version__, "rows": {"pandas": len(a), "spark": len(b)},
           "split_counts_agree": {c: a[c].value_counts().to_dict() == b[c].value_counts().to_dict()
                                  for c in ["split_main", "split_desc"]}}
    a, b = a.set_index("id").sort_index(), b.set_index("id").sort_index()
    res["same_loan_ids"] = bool(a.index.equals(b.index))
    diff = {}
    for c in a.columns:
        x, y = a[c], b[c]
        if x.dtype.kind in "fi" or y.dtype.kind in "fi":
            x, y = x.astype(float), y.astype(float)
            bad = ~(np.isclose(x, y, rtol=1e-9, atol=1e-9) | (x.isna() & y.isna()))
        else:
            bad = x.astype(str) != y.astype(str)
        diff[c] = int(bad.sum())
    res["loans_differing_by_column"] = diff
    res["identical"] = bool(res["same_loan_ids"] and not any(diff.values()))
    path = ROOT / "reports" / "aws" / "local_spark_check.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
