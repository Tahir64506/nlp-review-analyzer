"""Hand-check sheets for aspect extraction and named entities, and the scoring of the filled sheets.

  python src/annotation.py make    -> results/aspect_sample_to_label.csv (100 reviews)
                                      results/ner_sample_to_label.csv    (200 reviews)
  python src/annotation.py score   -> results/annotation_scores.json (reads the filled sheets)

How to fill a sheet (open the CSV in Excel or Sheets):
  - read the review, fix the `gold` column, and write y in the `done` column for every row you checked
  - aspects gold:  category:sentiment separated by |   e.g.  delivery:positive|price:negative
                   categories: quality, price, size, delivery, packaging, seller_service, color, authenticity
                   leave gold empty (and done = y) when the review mentions none of them
  - entities gold: text:kind separated by |            e.g.  Samsung:brand|Lahore:city
                   kinds: brand, product, city. leave gold empty (and done = y) when there are none
  The `predicted` column is the system output. Correct it into `gold`; do not just copy it without reading.
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pipeline import add_text_en, load_reviews  # noqa: E402

RES = ROOT / "results"
SEED = 42


def _fmt_aspects(s):
    return "|".join(f"{a['aspect']}:{a['sentiment']}" for a in json.loads(s))


def _fmt_ents(s):
    return "|".join(f"{e['text']}:{e['kind']}" for e in json.loads(s))


def make():
    d = add_text_en(load_reviews())
    ae = pd.read_csv(RES / "aspects_entities.csv")
    d = d.merge(ae, on="id")
    d = d[(d.split == "test") & (d.review_text.str.len() >= 15)]
    a = d.sample(100, random_state=SEED)
    n = d.sample(200, random_state=SEED + 1)
    pd.DataFrame({"id": a.id, "review": a.text_en, "predicted": a.aspects.map(_fmt_aspects),
                  "gold": "", "done": ""}).to_csv(RES / "aspect_sample_to_label.csv", index=False)
    pd.DataFrame({"id": n.id, "review": n.text_en, "predicted": n.entities.map(_fmt_ents),
                  "gold": "", "done": ""}).to_csv(RES / "ner_sample_to_label.csv", index=False)
    print("sheets written:", len(a), "aspect rows,", len(n), "entity rows")


def _items(s, lower=True):
    if pd.isna(s) or not str(s).strip():
        return set()
    return {x.strip().lower() if lower else x.strip() for x in str(s).split("|") if x.strip()}


def _prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4), "tp": tp, "fp": fp, "fn": fn}


def score():
    out = {}
    for name in ("aspect", "ner"):
        f = RES / f"{name}_sample_to_label.csv"
        s = pd.read_csv(f)
        s = s[s.done.astype(str).str.lower() == "y"]
        if s.empty:
            out[name] = "no rows marked done"
            continue
        variants = {"category_only": lambda x: {i.split(":")[0] for i in x}, "category_and_sentiment": lambda x: set(x)} \
            if name == "aspect" else {"text_and_kind": lambda x: set(x), "text_only": lambda x: {i.rsplit(":", 1)[0] for i in x}}
        res = {"rows_checked": len(s)}
        for vn, fn in variants.items():
            tp = fp = fn_ = 0
            for _, r in s.iterrows():
                pred, gold = fn(_items(r.predicted)), fn(_items(r.gold))
                tp += len(pred & gold)
                fp += len(pred - gold)
                fn_ += len(gold - pred)
            res[vn] = _prf(tp, fp, fn_)
        out[name] = res
    (RES / "annotation_scores.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    {"make": make, "score": score}[sys.argv[1]]()
