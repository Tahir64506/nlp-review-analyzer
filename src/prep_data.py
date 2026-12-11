"""Step 1: prepare the data.

Inputs  (data/raw):
  daraz_combined_reviews.csv   20,469 reviews, already merged, cleaned and split 80/10/10
  ruwv_pairs.csv               RUWV-NSR Roman Urdu -> English pairs
  ruwv_variants.csv            RUWV-NSR spelling variants

Outputs (data/processed):
  daraz_reviews.csv            Daraz reviews (checked, unchanged split)
  pairs_train/val/test.csv     translation pairs, split by unique Roman Urdu text
  spelling_map.json            variant -> common form
  prep_report.json             counts used in the report
"""
import json
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data/raw", ROOT / "data/processed"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42
report = {}


def clean_ws(s):
    return re.sub(r"\s+", " ", str(s)).strip()


# ---------------------------------------------------------------- Daraz reviews
d = pd.read_csv(RAW / "daraz_combined_reviews.csv")
assert len(d) == 20469 and d.id.is_unique
assert set(d.split) == {"train", "val", "test"}
assert set(d.sentiment) == {"positive", "negative", "neutral"}
d["review_text"] = d.review_text.map(clean_ws)
d.to_csv(OUT / "daraz_reviews.csv", index=False)
report["daraz_rows"] = len(d)
report["daraz_split"] = d.split.value_counts().to_dict()
report["daraz_sentiment_share"] = d.sentiment.value_counts(normalize=True).round(4).to_dict()
report["daraz_language"] = d.lang_estimate.value_counts().to_dict()

# ---------------------------------------------------------------- RUWV-NSR pairs
p = pd.read_csv(RAW / "ruwv_pairs.csv", encoding="utf-8", encoding_errors="replace")
p.columns = ["ru", "en", "sentiment"]
report["pairs_raw"] = len(p)
# The file is UTF-8 but some emoji bytes are cut off. Remove those broken characters
# instead of dropping the row; rows left empty are dropped below.
bad = p.ru.str.contains("\ufffd") | p.en.str.contains("\ufffd")
report["pairs_with_broken_characters_cleaned"] = int(bad.sum())
p["ru"] = p.ru.str.replace("\ufffd", "", regex=False)
p["en"] = p.en.str.replace("\ufffd", "", regex=False)
p["ru"] = p.ru.map(clean_ws)
p["en"] = p.en.map(clean_ws).str.strip('"')
n0 = len(p)
p = p[(p.ru != "") & (p.en != "")]
report["pairs_dropped_empty_after_cleaning"] = n0 - len(p)
key = p.ru.str.lower()
p = p.assign(key=key)
# one pair per unique Roman Urdu text (keep first) so no text is in both train and test
before = len(p)
p = p.drop_duplicates("key").reset_index(drop=True)
report["pairs_dropped_repeated_source_text"] = before - len(p)
report["pairs_kept"] = len(p)

# exclude texts that also appear in the Daraz reviews (26 found) so the two never mix
daraz_keys = set(d.review_text.str.lower())
overlap = p.key.isin(daraz_keys)
report["pairs_dropped_in_daraz"] = int(overlap.sum())
p = p[~overlap].reset_index(drop=True)

train, rest = train_test_split(p, test_size=0.2, random_state=SEED)
val, test = train_test_split(rest, test_size=0.5, random_state=SEED)
for name, part in [("train", train), ("val", val), ("test", test)]:
    part[["ru", "en"]].to_csv(OUT / f"pairs_{name}.csv", index=False)
report["pairs_split"] = {"train": len(train), "val": len(val), "test": len(test)}

# ---------------------------------------------------------------- spelling map
v = pd.read_csv(RAW / "ruwv_variants.csv", encoding="utf-8", encoding_errors="replace")
cols = ["var-1", "var-2", "var-3", "var-4", "var-5"]
report["variant_rows"] = len(v)
v = v.dropna(subset=["Common"])
report["variant_rows_without_common"] = report["variant_rows"] - len(v)
smap = {}
for _, r in v.iterrows():
    common = str(r["Common"]).strip().lower()
    for c in cols:
        if pd.notna(r[c]):
            w = str(r[c]).strip().lower()
            if w and w != common:
                smap.setdefault(w, common)
report["spelling_map_entries"] = len(smap)
(OUT / "spelling_map.json").write_text(json.dumps(smap, ensure_ascii=False, indent=0))

(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results/prep_report.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
