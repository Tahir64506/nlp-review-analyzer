# Model and experiment status

## Sentiment classification
- Model: `xlm-roberta-base`, fine-tuned for three labels: negative, neutral and positive.
- The user verified model loading and a sample prediction in Google Colab with CUDA available.
- The fine-tuned XLM-R weights are hosted on Hugging Face (`Tahir64506/xlmr-sentiment`) and are not stored in this repository. The app downloads them on first run, or set `XLMR_MODEL_DIR` to a local model folder.
- Latest held-out test metrics (2,047 reviews):
  - Without normalization: accuracy 0.8622, macro-F1 0.8093.
  - With normalization: accuracy 0.8505, macro-F1 0.7962.
- These results come from one run per setting with seed 42.

## Translation
- Fine-tuned model: `Helsinki-NLP/opus-mt-mul-en`.
- The fine-tuned Marian weights are hosted on Hugging Face (`Tahir64506/marian-ru-en`). Only its config and tokenizer files are in this repository; the app downloads the weights on first run.
- Translation output covers 5,715 non-English or mixed reviews, with no missing translations or duplicate IDs.
- Held-out RUWV-NSR translation metrics: BLEU 19.07 and chrF 43.39 after fine-tuning.
- The translation evaluation uses RUWV-NSR held-out pairs, not a separately hand-evaluated Daraz test set.

## Aspects and named entities
- Extraction output (`results/aspects_entities.csv`) covers all 20,469 reviews: 14,754 original English and 5,715 translated. There are 20,469 unique IDs and no missing rows (see `results/full_extraction_report.json`): 11,491 reviews have aspects and 1,809 have entities. These counts describe output, not accuracy.
- Aspect evaluation: 100 manually checked reviews; category-only F1 0.7757; category-and-sentiment F1 0.6330.
- NER evaluation: 200 manually checked reviews; exact text-and-kind F1 0.0400. This is a weak result and is reported transparently.

## App
- The Streamlit source loads models from configurable paths and uses CUDA when available.
- Verified (11-Dec-2026): both pages run without errors on CPU. Without model weights the single-review page uses TF-IDF + Logistic Regression and skips translation. With `models/marian_ru_en/` and `models/xlmr_sentiment/` filled in, it uses Marian and XLM-RoBERTa.
- The saved XLM-R weights are the run trained on normalized text, so the app feeds normalized text to it and the product summary uses the `pred_norm` column. This is the weaker of the two XLM-R runs (macro-F1 0.7962 vs 0.8093 raw).
