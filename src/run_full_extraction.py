"""Run aspect and named-entity extraction over every review with English text."""
import json
from pathlib import Path

import pandas as pd

from pipeline import ROOT, add_text_en, load_reviews, run_aspects_and_entities


def main():
    reviews = load_reviews()
    enriched = add_text_en(reviews)
    output = ROOT / "results/aspects_entities.csv"
    result = run_aspects_and_entities(enriched, output)

    summary = {
        "dataset_rows": int(len(reviews)),
        "dataset_unique_ids": int(reviews.id.nunique()),
        "english_text_rows": int(enriched.text_en.notna().sum()),
        "original_english_rows": int((enriched.text_en_source == "original").sum()),
        "translated_rows": int((enriched.text_en_source == "translation").sum()),
        "extraction_rows": int(len(result)),
        "extraction_unique_ids": int(result.id.nunique()),
        "rows_with_aspects": int(result.aspects.map(lambda x: x != "[]").sum()),
        "rows_with_entities": int(result.entities.map(lambda x: x != "[]").sum()),
        "missing_extraction_rows": int(len(set(reviews.id) - set(result.id))),
    }
    if summary["extraction_rows"] != summary["english_text_rows"]:
        raise RuntimeError("Extraction row count does not match available English text.")
    if summary["missing_extraction_rows"]:
        raise RuntimeError("Some reviews with English text are missing extraction output.")

    report_path = ROOT / "results/full_extraction_report.json"
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Saved: {output}")
    print(f"Saved: {report_path}")


if __name__ == "__main__":
    main()
