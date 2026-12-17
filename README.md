# Multilingual Product Review Analyzer - Phase 2 code

## What is in this folder
| Path | Step | What it does |
|---|---|---|
| `src/prep_data.py` | 1 | checks the Daraz CSV, builds translation pair splits and the spelling map from RUWV-NSR |
| `src/normalize.py` | 2 | cleaning and Roman Urdu spelling normalization |
| `src/baseline.py` | 4a | TF-IDF + Logistic Regression, with and without normalization |
| `notebooks/01_marian_translation.ipynb` | 3 | Marian fine-tuning, BLEU/chrF, translation of the Roman Urdu reviews (GPU) |
| `notebooks/02_xlmr_sentiment.ipynb` | 4b | XLM-RoBERTa, with and without normalization (GPU) |
| `src/aspects.py` | 5 | aspects (noun + opinion word) with sentiment |
| `src/ner.py` | 6 | brands, products, cities |
| `src/annotation.py` | 5, 6 | hand-check sheets and scoring |
| `src/summary.py`, `app/app.py` | 7 | product summary and the Streamlit demo |

## Included verified outputs
The processed dataset, baseline predictions and metrics, latest XLM-R predictions and metrics, translation results, and manually checked annotation sheets are included in `results/`. `results/aspects_entities.csv` covers all 20,469 reviews (14,754 original English plus 5,715 translated) with no missing IDs; see `results/full_extraction_report.json`. It was produced by `notebooks/04_full_aspect_ner_extraction_colab.ipynb`, which runs the same extraction pipeline on Colab.

## What you run (GPU, Colab or Kaggle)
1. Open the relevant Colab notebook in `notebooks/`, upload the project ZIP if required by the notebook, set the runtime to GPU, and run all cells.
2. `01_marian_translation.ipynb` gives `translation_results.zip` (+ `marian_ru_en_model.zip` for the demo).
3. `02_xlmr_sentiment.ipynb` gives `xlmr_results.zip` (+ `xlmr_sentiment_model.zip` for the demo).
4. Unzip the results into this project's `results/` folder (and the model zips into `models/marian_ru_en/` and `models/xlmr_sentiment/` if you want them in the demo).
5. Run `04_full_aspect_ner_extraction_colab.ipynb` to process the translated reviews as well. It saves `aspects_entities.csv` and `full_extraction_report.json` to `My Drive/NLP_OEL/full_extraction_results/`.

## What you check by hand (small samples)
`results/aspect_sample_to_label.csv` (100 reviews) and `results/ner_sample_to_label.csv` (200 reviews):
fix the `gold` column, put `y` in `done`, then run `python src/annotation.py score`.
Instructions are at the top of `src/annotation.py`. These sheets use the English reviews only. The completed sheets are retained as the independent evaluation set. Do not regenerate or overwrite them merely because extraction is run on the full dataset.

## Run the CPU stages
From the project root, install the requirements and run `bash run_all.sh`. The included processed dataset is used automatically; the two raw source CSVs are not included. The script preserves the manually completed annotation sheets.

## Models

The trained weights are hosted on Hugging Face (collection: https://huggingface.co/collections/Tahir64506/multilingual-review-analyzer) and are not stored in this repository:

- Sentiment (XLM-RoBERTa): https://huggingface.co/Tahir64506/xlmr-sentiment
- Roman Urdu to English translation (Marian): https://huggingface.co/Tahir64506/marian-ru-en

The app downloads them automatically on first run (about 1.4 GB) into `models/xlmr_sentiment/` and `models/marian_ru_en/`. To place them by hand, put the files directly in those folders (no nested folder). The XLM-R weights are the run trained on normalized text, so the app feeds normalized text to it. If the weights cannot be downloaded, the app falls back to TF-IDF + Logistic Regression and skips translation.

## Demo (Windows, uv)

```
uv venv
.venv\Scripts\activate
uv pip install -r requirements.txt
uv pip install https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
streamlit run app/app.py
```

On other systems, `python -m spacy download en_core_web_sm` installs the English model. The app uses CUDA when available and CPU otherwise. Screenshots of both pages are in `reports/screenshots/`.

To use a local copy of the weights instead, set `XLMR_MODEL_DIR` and `MARIAN_MODEL_DIR` to the model folders before starting Streamlit.

## Data and credits

See `DATASET_CARD.md` for how `data/processed/daraz_reviews.csv` was built. The two Daraz review datasets on Kaggle do not state a license, so check their terms before reusing the data. The translation pairs and the spelling map come from RUWV-NSR (Ahmed, 2024, Mendeley Data, DOI 10.17632/v5jfhsvtmd.5, CC BY 4.0).

Project by Tahir Ali for NLP Lab OEL (AIN472-L), Iqra University.

## Gradio demo (Colab)

Open `notebooks/05_gradio_app_colab.ipynb` in Colab, choose a T4 GPU and run all cells. It clones this repository, downloads the models from Hugging Face and prints a public `gradio.live` link. Locally: `python app/gradio_app.py --local`.
