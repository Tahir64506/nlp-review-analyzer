# Multilingual Product Review Analyzer

[![Full project in Colab](https://img.shields.io/badge/Colab-Full%20project-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/Tahir64506/nlp-review-analyzer/blob/main/notebooks/full_project_colab.ipynb)
[![Gradio demo](https://img.shields.io/badge/Gradio-Launch%20demo-F97316?logo=gradio&logoColor=white)](https://colab.research.google.com/github/Tahir64506/nlp-review-analyzer/blob/main/notebooks/00_run_app_colab.ipynb)
[![Models on Hugging Face](https://img.shields.io/badge/Hugging%20Face-Models-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/collections/Tahir64506/multilingual-review-analyzer)
[![Streamlit: run instructions](https://img.shields.io/badge/Streamlit-Run%20instructions-FF4B4B?logo=streamlit&logoColor=white)](#run-with-streamlit)

Sentiment, aspects and entities for Pakistani e-commerce reviews in English and Roman Urdu.

The Gradio button opens a Colab notebook; run all cells to get a temporary public link.

## Pipeline
```mermaid
flowchart LR
  A[Review] --> B[Normalize] --> C[XLM-R sentiment]
  B --> D[Marian translation] --> E[Aspects and entities]
  A -. English .-> E
  C --> F[Product summary]
  E --> F
```

## Dataset
20,469 Daraz reviews: 14,754 English, 4,814 Roman Urdu, 840 mixed, 61 Urdu script. Sentiment: 60% positive, 26% negative, 15% neutral. Split: 16,375 train, 2,047 validation, 2,047 test.

## Visual results
![Model comparison](results/model_comparison.png)

| XLM-R raw | XLM-R normalized |
|---|---|
| ![XLM-R raw](results/fig_cm_xlmr_raw.png) | ![XLM-R normalized](results/fig_cm_xlmr_norm.png) |

| TF-IDF raw | TF-IDF normalized |
|---|---|
| ![TF-IDF raw](results/fig_cm_baseline_raw.png) | ![TF-IDF normalized](results/fig_cm_baseline_norm.png) |

## App screenshots
These show the Streamlit version (`app/streamlit_app.py`). The Gradio app has the same two views.

![Single review](reports/screenshots/single_review_page.png)
![Product summary](reports/screenshots/product_summary_page.png)

## Run in Colab
[Demo only](https://colab.research.google.com/github/Tahir64506/nlp-review-analyzer/blob/main/notebooks/00_run_app_colab.ipynb), choose a T4 GPU, run all cells and open the `gradio.live` link.

Run locally: `pip install -r requirements.txt`, `python -m spacy download en_core_web_sm`, `python app/app.py --local`.

The full project notebook shows the code and outputs step by step. Set `RUN_TRAINING = True` to retrain the transformer models.

## Run with Streamlit
`streamlit run app/streamlit_app.py` (after installing the requirements and the spaCy model).

## Folders
| Path | Contents |
|---|---|
| `app/app.py` | Gradio app: single review and product summary |
| `app/streamlit_app.py` | the same demo in Streamlit |
| `src/` | data preparation, normalization, baseline, aspects, entities, summary |
| `notebooks/` | full project, app only (00), Marian training (01), XLM-R training (02), full extraction (04) |
| `data/processed/` | prepared reviews and translation pairs |
| `models/` | TF-IDF models and Marian tokenizer files |
| `results/` | predictions, metrics, hand-checked sheets |
| `reports/` | project report; its screenshots and text describe the Streamlit demo |

## Models
Downloaded on first run: [XLM-RoBERTa sentiment](https://huggingface.co/Tahir64506/xlmr-sentiment) and [Marian Roman Urdu to English](https://huggingface.co/Tahir64506/marian-ru-en). Without them the app uses TF-IDF and skips translation. The XLM-R model is the one trained on normalized text.

## Results (test set)
| Task | Score |
|---|---|
| Sentiment, XLM-R raw / normalized (macro-F1) | 0.809 / 0.796 |
| Sentiment, TF-IDF raw / normalized (macro-F1) | 0.798 / 0.796 |
| Translation | BLEU 19.07, chrF 43.39 |
| Aspects, category / with sentiment (F1) | 0.776 / 0.633 |
| Entities (F1) | 0.040 (weak) |

## Data and credits
See `DATASET_CARD.md`. The Daraz datasets on Kaggle state no license. Translation pairs and spelling map: RUWV-NSR (Ahmed, 2024, DOI 10.17632/v5jfhsvtmd.5, CC BY 4.0).

Project by Tahir Ali, NLP Lab OEL (AIN472-L), Iqra University.
