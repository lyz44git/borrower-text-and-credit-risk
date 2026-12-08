"""Build the analysis sample (src/btcr/sample.py) and write data/sample.parquet plus a count table.

    python3 scripts/01_build_sample.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from btcr.columns import BUREAU_APPLICATION, GRADE, check_features  # noqa: E402
from btcr.sample import build, check_plan  # noqa: E402

plan = check_plan()
check_features(BUREAU_APPLICATION + [GRADE])
d = build(ROOT / "data_raw" / "accepted_2007_to_2018Q4.csv.gz")
(ROOT / "data").mkdir(exist_ok=True)
d.to_parquet(ROOT / "data" / "sample.parquet", index=False)
counts = {
    "plan_sha256": plan,
    "loans": len(d),
    "split_main": d["split_main"].value_counts().to_dict(),
    "split_desc": d["split_desc"].value_counts().to_dict(),
    "with_description_by_split_desc": d.groupby("split_desc")["has_description"].sum().astype(int).to_dict(),
    "missing_share": d[BUREAU_APPLICATION].isna().mean().round(4)[lambda s: s > 0].to_dict(),
}
out = ROOT / "reports" / "step1"
out.mkdir(parents=True, exist_ok=True)
(out / "sample_counts.json").write_text(json.dumps(counts, indent=2))
print(json.dumps(counts, indent=2))
