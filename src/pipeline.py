"""Shared helpers: choose the English text for each review and run steps 5-6 over the whole dataset.

English text per review:
  english                   -> the original review
  roman_urdu / mixed / urdu -> the Marian translation from results/translations.csv (id, text_en), when it exists
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def load_reviews():
    return pd.read_csv(ROOT / "data/processed/daraz_reviews.csv")


def add_text_en(d, translations_path=None):
    """Adds text_en (NaN where no English text is available yet) and text_en_source."""
    tp = Path(translations_path) if translations_path else ROOT / "results/translations.csv"
    d = d.copy()
    d["text_en"] = d.review_text.where(d.lang_estimate == "english")
    d["text_en_source"] = d.text_en.notna().map({True: "original", False: None})
    if tp.exists():
        t = pd.read_csv(tp)[["id", "text_en"]].rename(columns={"text_en": "tr"})
        if t["id"].duplicated().any():
            raise ValueError("Translation file contains duplicate review IDs.")
        d = d.merge(t, on="id", how="left", validate="one_to_one")
        use = d.text_en.isna() & d.tr.notna()
        d.loc[use, "text_en"] = d.loc[use, "tr"]
        d.loc[use, "text_en_source"] = "translation"
        d = d.drop(columns="tr")
    return d


def run_aspects_and_entities(d, out_path=None):
    from aspects import extract_many
    from ner import entities_from_doc
    from aspects import nlp

    if d["id"].duplicated().any():
        raise ValueError("Input reviews contain duplicate IDs; refusing to write ambiguous extraction results.")
    have = d[d.text_en.notna()].copy()
    if have.empty:
        raise ValueError("No English text is available for aspect/entity extraction.")
    docs = list(nlp().pipe(have.text_en.astype(str).tolist(), batch_size=256))
    if len(docs) != len(have):
        raise RuntimeError(f"spaCy returned {len(docs)} docs for {len(have)} reviews.")
    from aspects import extract_from_doc
    res = pd.DataFrame({
        "id": have.id.values,
        "aspects": [json.dumps(extract_from_doc(x)) for x in docs],
        "entities": [json.dumps(entities_from_doc(x)) for x in docs],
    })
    out = Path(out_path) if out_path else ROOT / "results/aspects_entities.csv"
    if res["id"].duplicated().any() or len(res) != len(have):
        raise RuntimeError("Extraction output failed row-count or unique-ID validation.")
    res.to_csv(out, index=False)
    return res
