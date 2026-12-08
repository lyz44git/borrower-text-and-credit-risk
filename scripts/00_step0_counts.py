"""Step 0 of the plan: counts only, no outcome rates.

Reads the accepted-loans file and writes, by issue month and year for 36-month individual loans issued 2007-06 to
2015-12: the number of loans, how many reached a final status (the rest are excluded by the plan), and the share
with a job title and with a description after cleaning. Sets M*, the last issue month in which at least 25% of
loans have a description (design/analysis_plan.md, "Splits").

    python3 scripts/00_step0_counts.py [path to accepted_*.csv.gz]
"""
import glob
import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "step0"
FINAL = {"Fully Paid", "Charged Off", "Default",
         "Does not meet the credit policy. Status:Fully Paid",
         "Does not meet the credit policy. Status:Charged Off"}
STAMP = re.compile(r"Borrower added on \d{2}/\d{2}/\d{2}\s*>", re.I)
TAG = re.compile(r"<[^>]+>")


def clean_description(text):
    if not isinstance(text, str):
        return "", 0
    stamps = len(STAMP.findall(text))
    body = TAG.sub(" ", STAMP.sub(" ", text))
    return " ".join(body.split()), stamps


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else sorted(glob.glob(str(ROOT / "data_raw" / "**" / "accepted*.csv*"), recursive=True))[0]
    cols = ["id", "issue_d", "term", "loan_status", "desc", "emp_title", "application_type"]
    d = pd.read_csv(path, usecols=cols, dtype=str, low_memory=False)
    n_file = len(d)
    d["issue"] = pd.to_datetime(d["issue_d"], format="%b-%Y", errors="coerce")
    d = d[d["term"].str.strip().eq("36 months")
          & d["application_type"].fillna("Individual").str.strip().eq("Individual")
          & d["issue"].between("2007-06-01", "2015-12-01")].copy()
    d["final"] = d["loan_status"].isin(FINAL)
    clean = d["desc"].map(clean_description)
    d["has_desc"] = clean.map(lambda c: len(c[0]) > 0)
    d["has_title"] = d["emp_title"].fillna("").str.strip().ne("")

    month = (d.groupby(d["issue"].dt.strftime("%Y-%m"))
               .agg(loans=("id", "size"), final=("final", "sum"),
                    share_with_description=("has_desc", "mean"), share_with_job_title=("has_title", "mean")))
    year = (d.groupby(d["issue"].dt.year)
              .agg(loans=("id", "size"), final=("final", "sum"),
                   share_with_description=("has_desc", "mean"), share_with_job_title=("has_title", "mean")))
    year["excluded_not_final"] = year["loans"] - year["final"]
    m_star = month.index[month["share_with_description"] >= 0.25].max()

    OUT.mkdir(parents=True, exist_ok=True)
    month.round(4).to_csv(OUT / "counts_by_issue_month.csv")
    year.round(4).to_csv(OUT / "counts_by_issue_year.csv")
    summary = {"file": Path(path).name, "rows_in_file": n_file, "loans_in_sample": int(len(d)),
               "loans_final_status": int(d["final"].sum()), "M_star": m_star,
               "excluded_statuses": d.loc[~d["final"], "loan_status"].value_counts().to_dict()}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(year.round(3).to_string())


if __name__ == "__main__":
    main()
