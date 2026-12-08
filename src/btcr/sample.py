"""The analysis sample of design/analysis_plan.md: one row per 36-month individual loan issued 2007-06 to 2015-12
that reached a final status, with the fixed features, the outcome, cleaned text and the two splits."""
import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / "design" / "analysis_plan.md"
HASHES = ROOT / "logs" / "plan_hash.txt"

BAD = {"Charged Off", "Default", "Does not meet the credit policy. Status:Charged Off"}
GOOD = {"Fully Paid", "Does not meet the credit policy. Status:Fully Paid"}
STAMP = re.compile(r"Borrower added on \d{2}/\d{2}/\d{2}\s*>", re.I)
TAG = re.compile(r"<[^>]+>")
NONWORD = re.compile(r"[^a-z0-9 ]+")

READ = ["id", "issue_d", "term", "application_type", "loan_status", "loan_amnt", "annual_inc", "verification_status",
        "dti", "emp_length", "home_ownership", "purpose", "addr_state", "fico_range_low", "fico_range_high",
        "earliest_cr_line", "open_acc", "total_acc", "revol_bal", "revol_util", "inq_last_6mths", "delinq_2yrs",
        "pub_rec", "mths_since_last_delinq", "sub_grade", "emp_title", "desc"]

M_STAR = "2014-03"                       # reports/step0/summary.json
MAIN = {"fit": ("2007-06", "2012-12"), "valid": ("2013-01", "2013-12"), "test": ("2014-01", "2015-12")}


def check_plan():
    """Stop if design/analysis_plan.md is not the file whose hash was recorded first."""
    recorded = HASHES.read_text().split()[0]
    current = hashlib.sha256(PLAN.read_bytes()).hexdigest()
    if current != recorded:
        raise RuntimeError(f"analysis plan changed: {current} != recorded {recorded}")
    return current


def clean_description(text):
    if not isinstance(text, str):
        return "", 0
    stamps = len(STAMP.findall(text))
    body = TAG.sub(" ", STAMP.sub(" ", text))
    return " ".join(body.split()), stamps


def clean_title(text):
    if not isinstance(text, str):
        return ""
    return " ".join(NONWORD.sub(" ", text.lower()).split())


def description_splits(months):
    """Months up to M*, in time order: first 60% fit, next 15% validation, last 25% test (by months)."""
    window = sorted(m for m in set(months) if m <= M_STAR)
    n = len(window)
    i60, i75 = int(round(0.60 * n)), int(round(0.75 * n))
    out = {m: "fit" for m in window[:i60]}
    out.update({m: "valid" for m in window[i60:i75]})
    out.update({m: "test" for m in window[i75:]})
    return out


def build(path):
    d = pd.read_csv(path, usecols=READ, low_memory=False,
                    dtype={"id": str, "desc": str, "emp_title": str, "earliest_cr_line": str, "issue_d": str})
    d["issue"] = pd.to_datetime(d["issue_d"], format="%b-%Y", errors="coerce")
    d = d[d["term"].astype(str).str.strip().eq("36 months")
          & d["application_type"].fillna("Individual").str.strip().eq("Individual")
          & d["issue"].between("2007-06-01", "2015-12-01")
          & d["loan_status"].isin(BAD | GOOD)].copy()
    d["default"] = d["loan_status"].isin(BAD).astype(np.int8)
    d["month"] = d["issue"].dt.strftime("%Y-%m")
    d["year"] = d["issue"].dt.year

    d["log_annual_inc"] = np.log1p(pd.to_numeric(d["annual_inc"], errors="coerce"))
    d["fico"] = (d["fico_range_low"] + d["fico_range_high"]) / 2
    ecl = pd.to_datetime(d["earliest_cr_line"], format="%b-%Y", errors="coerce")
    d["credit_history_months"] = (d["issue"].dt.year - ecl.dt.year) * 12 + (d["issue"].dt.month - ecl.dt.month)
    if d["revol_util"].dtype == object:
        d["revol_util"] = pd.to_numeric(d["revol_util"].str.rstrip("%"), errors="coerce")
    for c in ["verification_status", "emp_length", "home_ownership", "purpose", "addr_state"]:
        d[c] = d[c].fillna("missing").astype(str).str.strip()

    d["job_title"] = d["emp_title"].map(clean_title)
    cleaned = d["desc"].map(clean_description)
    d["description"] = cleaned.map(lambda c: c[0])
    d["added_on_stamps"] = cleaned.map(lambda c: c[1]).astype(np.int16)
    d["has_description"] = (d["description"].str.len() > 0).astype(np.int8)
    d["log_words"] = np.log1p(d["description"].str.split().str.len().fillna(0))

    d["split_main"] = "none"
    for name, (a, b) in MAIN.items():
        d.loc[d["month"].between(a, b), "split_main"] = name
    d["split_desc"] = d["month"].map(description_splits(d["month"])).fillna("after")

    keep = ["id", "month", "year", "default", "loan_amnt", "log_annual_inc", "verification_status", "dti",
            "emp_length", "home_ownership", "purpose", "addr_state", "fico", "credit_history_months", "open_acc",
            "total_acc", "revol_bal", "revol_util", "inq_last_6mths", "delinq_2yrs", "pub_rec",
            "mths_since_last_delinq", "sub_grade", "job_title", "description", "added_on_stamps",
            "has_description", "log_words", "split_main", "split_desc"]
    # one row order for every run (the Spark build does not keep the file order): loan id, ascending
    return d[keep].sort_values("id", key=lambda s: s.astype(np.int64)).reset_index(drop=True)
