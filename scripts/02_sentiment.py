"""D1 of the plan: sentiment of each description.

Primary: DistilBERT fine-tuned on SST-2, probability of positive, first 512 tokens, no fine-tuning.
Secondary: VADER compound score. Writes data/sentiment.parquet and reports/step2/sentiment_model.json.

    python3 scripts/02_sentiment.py
"""
import json
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from btcr.sample import check_plan  # noqa: E402

MODEL = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"

check_plan()
d = pd.read_parquet(ROOT / "data" / "sample.parquet", columns=["id", "description", "has_description"])
d = d[d["has_description"] == 1].reset_index(drop=True)
path = snapshot_download(MODEL, allow_patterns=["*.json", "*.safetensors", "*.txt"])
revision = Path(path).name
tok = AutoTokenizer.from_pretrained(path)
model = AutoModelForSequenceClassification.from_pretrained(path).eval()
dev = "mps" if torch.backends.mps.is_available() else "cpu"
model.to(dev)
pos = model.config.label2id.get("POSITIVE", 1)

texts = d["description"].tolist()
order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
probs = [0.0] * len(texts)
t0 = time.time()
with torch.no_grad():
    for s in range(0, len(order), 128):
        idx = order[s:s + 128]
        enc = tok([texts[i] for i in idx], truncation=True, max_length=512, padding=True, return_tensors="pt").to(dev)
        p = torch.softmax(model(**enc).logits.float(), dim=-1)[:, pos].cpu().tolist()
        for i, v in zip(idx, p):
            probs[i] = v
vader = SentimentIntensityAnalyzer()
d["sentiment_sst2"] = probs
d["sentiment_vader"] = [vader.polarity_scores(t)["compound"] for t in texts]
d[["id", "sentiment_sst2", "sentiment_vader"]].to_parquet(ROOT / "data" / "sentiment.parquet", index=False)
out = ROOT / "reports" / "step2"
out.mkdir(parents=True, exist_ok=True)
info = {"model": MODEL, "revision": revision, "device": dev, "texts": len(texts), "seconds": round(time.time() - t0),
        "max_tokens": 512, "fine_tuned": False, "secondary": "vaderSentiment " + __import__("vaderSentiment").__version__
        if hasattr(__import__("vaderSentiment"), "__version__") else "vaderSentiment"}
(out / "sentiment_model.json").write_text(json.dumps(info, indent=2))
print(json.dumps(info, indent=2))
