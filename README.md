# Multilingual Product Review Analyzer

Sentiment, aspects and entities for Pakistani e-commerce reviews (English and Roman Urdu), with a Gradio demo.

## Run in Colab
[Open the notebook](https://colab.research.google.com/github/Tahir64506/nlp-review-analyzer/blob/main/notebooks/00_run_app_colab.ipynb), choose a T4 GPU, run all cells and open the `gradio.live` link.

Run locally: `pip install -r requirements.txt`, `python -m spacy download en_core_web_sm`, `python app/app.py --local`.

## Folders
| Path | Contents |
|---|---|
| `app/app.py` | Gradio app: single review and product summary |
| `src/` | data preparation, normalization, baseline, aspects, entities, summary |
| `notebooks/` | app (00), Marian training (01), XLM-R training (02), full extraction (04) |
| `data/processed/` | prepared reviews and translation pairs |
| `models/` | TF-IDF models and Marian tokenizer files |
| `results/` | predictions, metrics, hand-checked sheets |
| `reports/` | project report; its screenshots and text describe the earlier Streamlit demo |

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
