"""Figures for the README, from reports/*/results.json and data/sample.parquet.

    python3 scripts/07_figures.py
"""
import json
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left"})


def load(name):
    return json.loads((ROOT / "reports" / name / "results.json").read_text())


def dots(ax, rows, xlabel):
    """rows: (label, real interval, placebo interval or None), top to bottom."""
    for i, (label, real, plac) in enumerate(rows):
        yv = len(rows) - 1 - i
        for iv, color, dy, name in [(real, BLUE, 0.12, "text"), (plac, ORANGE, -0.12, "placebo")]:
            if iv is None:
                continue
            ax.plot(iv["ci95"], [yv + dy] * 2, color=color, lw=2, solid_capstyle="round")
            ax.plot(iv["estimate"], yv + dy, "o", ms=8, color=color, mec="white", mew=2, label=name)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1])
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    h, lab = ax.get_legend_handles_labels()
    keep = dict(zip(lab, h))
    ax.legend(keep.values(), keep.keys(), frameon=False, loc="lower right")


def gains():
    m, d, o = load("main"), load("description"), load("occupation")
    rows = [("Job title, fitted on\nemployer names (2014-15)", m["gains"]["B+G+J minus B+G"],
             m["gains"]["B+G+J placebo minus B+G"]),
            ("Job title, fitted on\noccupations (2015)*", o["B+G+J minus B+G"], o["B+G+J placebo minus B+G"]),
            ("Description: presence\nand length", d["gains"]["B+G+J+D0 minus B+G+J"], None),
            ("Description: sentiment", d["gains"]["B+G+J+D0+D1 minus B+G+J+D0"],
             d["gains"]["B+G+J+D0+D1 placebo minus B+G+J+D0"]),
            ("Description: content", d["gains"]["B+G+J+D0+D1+D2 minus B+G+J+D0+D1"],
             d["gains"]["B+G+J+D0+D1+D2 placebo minus B+G+J+D0+D1"])]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    dots(ax, rows, "Test AUC gain over the previous layer (95% interval, states resampled)")
    ax.set_title("Test AUC gain: each text layer and its placebo")
    fig.text(0.01, 0.01, "* exploratory, chosen after the main-window result", color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIG / "auc_gains.png", dpi=200)


def fields():
    s = pd.read_parquet(ROOT / "data" / "sample.parquet", columns=["month", "job_title", "has_description"])
    employers = {"us army", "walmart", "bank of america", "usps", "at t", "kaiser permanente", "ibm", "wells fargo",
                 "verizon wireless", "us air force", "us navy", "ups", "jp morgan chase", "self employed"}
    jobs = {"teacher", "manager", "registered nurse", "rn", "supervisor", "sales", "owner", "driver",
            "office manager", "project manager", "general manager", "director"}
    g = s.groupby("month")
    by = pd.DataFrame({"description": g["has_description"].mean(),
                       "employer": g["job_title"].agg(lambda x: x.isin(employers).mean()),
                       "occupation": g["job_title"].agg(lambda x: x.isin(jobs).mean())})
    by.index = pd.PeriodIndex(by.index, freq="M").to_timestamp()
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.4), sharex=True)
    a.plot(by.index, by["description"] * 100, color=BLUE, lw=2)
    a.set_title("Loans with a description, %")
    b.plot(by.index, by["occupation"] * 100, color=BLUE, lw=2, label="12 common occupations")
    b.plot(by.index, by["employer"] * 100, color=ORANGE, lw=2, label="14 common employers")
    b.set_title("Job-title field: share of loans, %")
    b.legend(frameon=False, loc="center left")
    a.axvline(pd.Timestamp("2014-03-01"), color=INK2, lw=1, ls=":")
    for ax in (a, b):
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    a.text(pd.Timestamp("2014-05-01"), 80, "M* = 2014-03", color=INK2, fontsize=8)
    b.axvline(pd.Timestamp("2013-10-01"), color=INK2, lw=1, ls="--")
    b.text(pd.Timestamp("2013-08-01"), 7, "2013-10", color=INK2, fontsize=8, ha="right")
    fig.tight_layout()
    fig.savefig(FIG / "text_fields_by_month.png", dpi=200)


def decisions():
    m, d, o = load("main"), load("description"), load("occupation")
    pick = lambda r, k: r["decision"][k]["defaults_avoided_per_10000"]  # noqa: E731
    rows = [("Job title (employer names)", pick(m, "B+G+J vs B+G, all"), pick(m, "B+G+J vs B+G, short_history")),
            ("Job title (occupations)*", pick(o, "B+G+J vs B+G, all"), pick(o, "B+G+J vs B+G, short_history")),
            ("Description presence\nand length", pick(d, "B+G+J+D0 vs B+G+J, all"),
             pick(d, "B+G+J+D0 vs B+G+J, short_history")),
            ("Description content", pick(d, "B+G+J+D0+D1+D2 vs B+G+J+D0+D1, all"),
             pick(d, "B+G+J+D0+D1+D2 vs B+G+J+D0+D1, short_history")),
            ]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for i, (label, allv, short) in enumerate(rows):
        yv = len(rows) - 1 - i
        for iv, color, dy, name in [(allv, BLUE, 0.12, "all test loans"), (short, ORANGE, -0.12, "short credit history")]:
            ax.plot(iv["ci95"], [yv + dy] * 2, color=color, lw=2, solid_capstyle="round")
            ax.plot(iv["estimate"], yv + dy, "o", ms=8, color=color, mec="white", mew=2, label=name)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1])
    ax.set_xlabel("Against the previous layer (95% interval, states resampled)")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    h, lab = ax.get_legend_handles_labels()
    keep = dict(zip(lab, h))
    ax.legend(keep.values(), keep.keys(), frameon=False, loc="lower right")
    ax.set_title("Defaults avoided per 10,000 loans, riskiest 10% declined")
    fig.text(0.01, 0.01, "* exploratory", color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIG / "decisions.png", dpi=200)


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    gains()
    fields()
    decisions()
