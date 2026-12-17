"""Gradio demo: Multilingual Product Review Analyzer.   Run:  python app/gradio_app.py"""
import os
import sys
from functools import lru_cache
from pathlib import Path

import gradio as gr
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aspects import extract_from_doc, nlp  # noqa: E402
from ner import entities_from_doc  # noqa: E402
from normalize import load_map, normalize_text  # noqa: E402
from summary import load_scored_reviews, products_table, summarize_product  # noqa: E402

# Model weights are hosted on Hugging Face and downloaded on first run (not stored in the git repo).
HF_MODELS = {
    "models/xlmr_sentiment": "Tahir64506/xlmr-sentiment",
    "models/marian_ru_en": "Tahir64506/marian-ru-en",
}


def ensure_models():
    from huggingface_hub import snapshot_download
    for rel, repo in HF_MODELS.items():
        d = ROOT / rel
        if not (d / "model.safetensors").exists():
            try:
                snapshot_download(repo_id=repo, local_dir=d)
            except Exception as e:  # offline or repo not reachable: the app falls back to TF-IDF
                print(f"Could not download {repo}: {e}")


LABELS = ["negative", "neutral", "positive"]
COLORS = {"positive": "#2e7d32", "neutral": "#9e9e9e", "negative": "#c62828"}


@lru_cache(maxsize=None)
def tfidf_model():
    return joblib.load(ROOT / "models/tfidf_lr_norm.joblib")


def model_device():
    """Use CUDA when available, otherwise CPU."""
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@lru_cache(maxsize=None)
def marian():
    d = Path(os.environ.get("MARIAN_MODEL_DIR", ROOT / "models/marian_ru_en"))
    if not d.exists():
        return None
    try:
        import torch
        from transformers import MarianMTModel, MarianTokenizer
        tok = MarianTokenizer.from_pretrained(d)
        model = MarianMTModel.from_pretrained(d).to(model_device())
        model.eval()
        return tok, model
    except Exception as e:  # transformers, torch, or model files unavailable
        print(f"Translation model found but not loadable: {e}")
        return None


@lru_cache(maxsize=None)
def xlmr():
    # Set XLMR_MODEL_DIR to the model folder, e.g. the folder on mounted Google Drive.
    d = Path(os.environ.get("XLMR_MODEL_DIR", ROOT / "models/xlmr_sentiment"))
    if not d.exists():
        return None
    try:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(d)
        model = AutoModelForSequenceClassification.from_pretrained(d).to(model_device())
        model.eval()
        return tok, model
    except Exception as e:
        print(f"XLM-RoBERTa model found but not loadable: {e}")
        return None


@lru_cache(maxsize=None)
def reviews():
    return load_scored_reviews()


def guess_language(text):
    """Rough guess: share of words that are known Roman Urdu spellings (from the RUWV-NSR map)."""
    smap = load_map()
    known = set(smap) | set(smap.values())
    words = [w for w in text.lower().split() if w.isalpha()]
    if any("؀" <= c <= "ۿ" for c in text):
        return "urdu_script"
    if not words:
        return "english"
    share = sum(w in known and w not in {"a", "i", "in", "is", "to", "the", "me", "it", "on", "at"} for w in words) / len(words)
    return "roman_urdu" if share >= 0.3 else "english"


def translate(text):
    m = marian()
    if m is None:
        return None
    tok, model = m
    import torch
    batch = tok([text], return_tensors="pt", truncation=True, max_length=128)
    batch = {k: v.to(next(model.parameters()).device) for k, v in batch.items()}
    with torch.no_grad():
        out = model.generate(**batch, num_beams=4, max_new_tokens=128)
    return tok.decode(out[0], skip_special_tokens=True)


def sentiment(text_norm):
    m = xlmr()
    if m is not None:
        import torch
        tok, model = m
        inputs = tok(text_norm, return_tensors="pt", truncation=True, max_length=128)
        inputs = {k: v.to(next(model.parameters()).device) for k, v in inputs.items()}
        with torch.no_grad():
            logits = model(**inputs).logits
        probs = torch.softmax(logits, -1)[0].tolist()
        labels = [model.config.id2label[i].lower() for i in range(len(probs))]
        return dict(zip(labels, probs)), "XLM-RoBERTa"
    model = tfidf_model()
    probs = model.predict_proba([text_norm])[0]
    return dict(zip(model.classes_, probs)), "TF-IDF + Logistic Regression"


def analyze(text):
    empty = pd.DataFrame({"result": ["not available"]})
    if not text or not text.strip():
        return "Please enter a review.", "", "", {}, empty, empty
    lang = guess_language(text)
    norm = normalize_text(text, lang)
    english = text if lang == "english" else translate(norm)
    shown = "Not needed (English review)" if lang == "english" else (english or "Translation model not loaded")
    probs, used = sentiment(norm)
    asp_df, ent_df = empty, empty
    if english:
        doc = nlp()(english)
        asp = extract_from_doc(doc)
        ents = entities_from_doc(doc)
        asp_df = (pd.DataFrame(asp).rename(columns={"noun": "word", "opinion": "opinion word"})
                  if asp else pd.DataFrame({"result": ["no aspect found"]}))
        ent_df = pd.DataFrame(ents)[["text", "kind"]] if ents else pd.DataFrame({"result": ["no entity found"]})
    info = f"Guessed language: **{lang}** | Sentiment model: **{used}**"
    return info, norm, shown, {k: float(v) for k, v in probs.items()}, asp_df, ent_df


def product(pid):
    d = reviews()
    sub = d[d.product_id == pid]
    s = summarize_product(sub)
    share = s["sentiment_share_percent"]
    md = f"### {s['n_reviews']} reviews\n"
    md += " | ".join(f"**{k}**: {share[k]:.0f}%" for k in ("positive", "neutral", "negative"))
    for title, key in (("Most praised", "top_praised"), ("Most common complaints", "top_complaints")):
        md += f"\n\n**{title}:** " + (", ".join(f"{a} ({n})" for a, n in s[key]) or "no aspect found yet")
    if s["n_reviews_with_aspect_extraction"] < s["n_reviews"]:
        md += f"\n\nAspects are available for {s['n_reviews_with_aspect_extraction']} of {s['n_reviews']} reviews."
    ex = [[k, t] for k in ("negative", "positive") for t in sub[sub.pred_sentiment == k].review_text.head(3)]
    return md, pd.DataFrame(ex, columns=["sentiment", "review"])


def build():
    table = products_table(reviews(), min_reviews=10)
    choices = [(f"{p}  ({int(table.loc[p, 'n_reviews'])} reviews)", p) for p in table.index.tolist()]
    with gr.Blocks(title="Review Analyzer") as demo:
        gr.Markdown("# Multilingual Product Review Analyzer")
        with gr.Tab("Single review"):
            text = gr.Textbox(label="Review (English, Roman Urdu or a mix)", lines=3,
                              value="Delivery was bohat fast lekin packing acha nahi tha, quality theek hai")
            button = gr.Button("Analyze", variant="primary")
            info = gr.Markdown()
            with gr.Row():
                norm = gr.Textbox(label="Normalized text")
                english = gr.Textbox(label="English translation")
            label = gr.Label(label="Sentiment")
            aspects = gr.Dataframe(label="Aspects")
            entities = gr.Dataframe(label="Entities")
            button.click(analyze, text, [info, norm, english, label, aspects, entities])
        with gr.Tab("Product summary"):
            pid = gr.Dropdown(choices=choices, value=choices[0][1], label="Product ID")
            summary = gr.Markdown()
            examples = gr.Dataframe(label="Example reviews", wrap=True)
            pid.change(product, pid, [summary, examples])
            demo.load(product, pid, [summary, examples])
    return demo


if __name__ == "__main__":
    ensure_models()
    build().queue().launch(share="--local" not in sys.argv)
