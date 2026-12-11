"""Step 7: product summary for the seller.

summarize_product(df) takes the reviews of one product (with columns: pred_sentiment, aspects) and returns
  n_reviews, sentiment share, most praised aspects, most common complaints
"""
import json
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def load_scored_reviews():
    """Load reviews, sentiment predictions, translations and available extraction output."""
    d = pd.read_csv(ROOT / "data/processed/daraz_reviews.csv")
    if d.id.duplicated().any():
        raise ValueError("Processed review dataset contains duplicate IDs")

    base = pd.read_csv(RES / "baseline_predictions.csv")[["id", "pred_norm"]].rename(
        columns={"pred_norm": "pred_sentiment"})
    if base.id.duplicated().any():
        raise ValueError("Baseline predictions contain duplicate IDs")
    d = d.merge(base, on="id", how="left", validate="one_to_one")
    d["sentiment_model"] = "TF-IDF + Logistic Regression"

    xp = RES / "xlmr_predictions.csv"
    if xp.exists():
        x = pd.read_csv(xp)
        col = "pred_norm" if "pred_norm" in x.columns else [c for c in x.columns if c.startswith("pred")][0]
        x = x[["id", col]].rename(columns={col: "pred_x"})
        if x.id.duplicated().any():
            raise ValueError("XLM-R predictions contain duplicate IDs")
        d = d.merge(x, on="id", how="left", validate="one_to_one")
        has = d.pred_x.notna()
        d.loc[has, "pred_sentiment"] = d.loc[has, "pred_x"]
        d.loc[has, "sentiment_model"] = "XLM-RoBERTa"
        d = d.drop(columns="pred_x")

    # Track translation availability independently from whether aspect/NER extraction ran.
    d["has_english_text"] = d.lang_estimate.eq("english")
    tp = RES / "translations.csv"
    if tp.exists():
        tr = pd.read_csv(tp)[["id", "text_en"]]
        if tr.id.duplicated().any():
            raise ValueError("Translation results contain duplicate IDs")
        translated_ids = set(tr.loc[tr.text_en.notna(), "id"])
        d["has_english_text"] = d.has_english_text | d.id.isin(translated_ids)

    ae = RES / "aspects_entities.csv"
    d["aspects"] = "[]"
    d["entities"] = "[]"
    d["has_aspect_extraction"] = False
    if ae.exists():
        a = pd.read_csv(ae)
        if a.id.duplicated().any():
            raise ValueError("Aspect/entity results contain duplicate IDs")
        extracted_ids = set(a.id)
        d["has_aspect_extraction"] = d.id.isin(extracted_ids)
        d = d.merge(a, on="id", how="left", suffixes=("", "_extracted"), validate="one_to_one")
        if "aspects_extracted" in d.columns:
            d["aspects"] = d.aspects_extracted.fillna("[]")
            d = d.drop(columns=["aspects_extracted"])
        else:
            d["aspects"] = d.aspects.fillna("[]")
        if "entities_extracted" in d.columns:
            d["entities"] = d.entities_extracted.fillna("[]")
            d = d.drop(columns=["entities_extracted"])
        elif "entities" in d.columns:
            d["entities"] = d.entities.fillna("[]")
    return d


def summarize_product(df, top_k=3):
    n = len(df)
    share = (df.pred_sentiment.value_counts(normalize=True) * 100).round(1).to_dict()
    share = {k: share.get(k, 0.0) for k in ("positive", "neutral", "negative")}
    praised, complaints = Counter(), Counter()
    reviews_with_aspects = 0
    for s in df.aspects:
        items = json.loads(s)
        reviews_with_aspects += bool(items)
        for it in items:
            if it["sentiment"] == "positive":
                praised[it["aspect"]] += 1
            elif it["sentiment"] == "negative":
                complaints[it["aspect"]] += 1
    return {
        "n_reviews": n,
        "n_reviews_with_english_text": int(df.has_english_text.sum()),
        "n_reviews_with_aspect_extraction": int(df.has_aspect_extraction.sum()),
        "sentiment_share_percent": share,
        "top_praised": praised.most_common(top_k),
        "top_complaints": complaints.most_common(top_k),
    }


def products_table(d, min_reviews=10):
    p = d[d.product_id.notna()]
    g = p.groupby("product_id")
    t = g.agg(n_reviews=("id", "count"), positive=("pred_sentiment", lambda s: (s == "positive").mean() * 100),
              negative=("pred_sentiment", lambda s: (s == "negative").mean() * 100)).round(1)
    return t[t.n_reviews >= min_reviews].sort_values("n_reviews", ascending=False)


if __name__ == "__main__":
    d = load_scored_reviews()
    t = products_table(d)
    print(t.head())
    pid = t.index[0]
    print(summarize_product(d[d.product_id == pid]))
