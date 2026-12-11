"""Streamlit demo: Multilingual Product Review Analyzer.   Run:  streamlit run app/app.py

Page 1  Single review: normalize -> (translate) -> sentiment -> aspects -> entities
Page 2  Product summary: sentiment share, most praised aspects, most common complaints

Works with only the files made on this machine (TF-IDF model). If the Colab notebooks' outputs are copied
into the project, it uses them automatically:
  models/marian_ru_en/        fine-tuned translation model       -> translates Roman Urdu reviews
  models/xlmr_sentiment/      fine-tuned XLM-RoBERTa             -> used for sentiment
  results/translations.csv, results/xlmr_predictions.csv         -> used in the product summary
"""
import json
import os
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aspects import extract_from_doc, nlp  # noqa: E402
from ner import entities_from_doc  # noqa: E402
from normalize import load_map, normalize_text  # noqa: E402
from summary import load_scored_reviews, products_table, summarize_product  # noqa: E402

st.set_page_config(page_title="Review Analyzer", layout="wide")

# Model weights are hosted on Hugging Face and downloaded on first run (not stored in the git repo).
HF_MODELS = {
    "models/xlmr_sentiment": "Tahir64506/xlmr-sentiment",
    "models/marian_ru_en": "Tahir64506/marian-ru-en",
}


@st.cache_resource(show_spinner="Downloading models from Hugging Face (first run only)...")
def ensure_models():
    from huggingface_hub import snapshot_download
    for rel, repo in HF_MODELS.items():
        d = ROOT / rel
        if not (d / "model.safetensors").exists():
            try:
                snapshot_download(repo_id=repo, local_dir=d)
            except Exception as e:  # offline or repo not reachable: the app falls back to TF-IDF
                st.sidebar.warning(f"Could not download {repo}: {e}")


ensure_models()
LABELS = ["negative", "neutral", "positive"]
COLORS = {"positive": "#2e7d32", "neutral": "#9e9e9e", "negative": "#c62828"}


@st.cache_resource
def tfidf_model():
    return joblib.load(ROOT / "models/tfidf_lr_norm.joblib")


def model_device():
    """Use CUDA when available, otherwise CPU."""
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@st.cache_resource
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
        st.sidebar.warning(f"Translation model found but not loadable: {e}")
        return None


@st.cache_resource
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
        st.sidebar.warning(f"XLM-RoBERTa model found but not loadable: {e}")
        return None


@st.cache_data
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


def bar(share):
    cols = st.columns(3)
    for c, k in zip(cols, ("positive", "neutral", "negative")):
        c.markdown(f"<div style='color:{COLORS[k]};font-size:28px;font-weight:600'>{share[k]:.0f}%</div>"
                   f"<div style='color:#666'>{k}</div>", unsafe_allow_html=True)


page = st.sidebar.radio("Page", ["Single review", "Product summary"])

if page == "Single review":
    st.title("Single review")
    sample = "Delivery was bohat fast lekin packing acha nahi tha, quality theek hai"
    text = st.text_area("Paste a review (English, Roman Urdu or a mix)", sample, height=110)
    if st.button("Analyze") and text.strip():
        lang = guess_language(text)
        norm = normalize_text(text, lang)
        st.caption(f"Guessed language: **{lang}**")
        c1, c2 = st.columns(2)
        c1.markdown("**1. Normalized text**")
        c1.code(norm, wrap_lines=True)
        english = text if lang == "english" else None
        if lang != "english":
            tr = translate(norm)
            c2.markdown("**2. English translation**")
            if tr is None:
                c2.info("Translation model not installed yet (models/marian_ru_en). "
                        "Aspects and entities need English text, so they are skipped for this review.")
            else:
                c2.code(tr, wrap_lines=True)
                english = tr
        probs, used = sentiment(norm)
        st.markdown(f"**3. Sentiment** ({used})")
        top = max(probs, key=probs.get)
        st.markdown(f"<span style='color:{COLORS.get(top, '#000')};font-size:26px;font-weight:600'>{top}</span>",
                    unsafe_allow_html=True)
        st.bar_chart(pd.Series(probs).reindex(LABELS).fillna(0))
        if english:
            doc = nlp()(english)
            st.markdown("**4. Aspects**")
            asp = extract_from_doc(doc)
            st.dataframe(pd.DataFrame(asp).rename(columns={"aspect": "aspect", "noun": "word", "opinion": "opinion word"})
                         if asp else pd.DataFrame({"result": ["no aspect found"]}), hide_index=True)
            st.markdown("**5. Entities**")
            ents = entities_from_doc(doc)
            st.dataframe(pd.DataFrame(ents)[["text", "kind"]] if ents else pd.DataFrame({"result": ["no entity found"]}),
                         hide_index=True)

else:
    st.title("Product summary")
    d = reviews()
    t = products_table(d, min_reviews=10)
    st.caption(f"{len(t)} products with at least 10 reviews. Sentiment model: {d.sentiment_model.iloc[0]} "
               "(saved test-run predictions).")
    pid = st.selectbox("Product ID", t.index.tolist(),
                       format_func=lambda p: f"{p}  ({int(t.loc[p, 'n_reviews'])} reviews)")
    sub = d[d.product_id == pid]
    s = summarize_product(sub)
    st.subheader(f"{s['n_reviews']} reviews")
    bar(s["sentiment_share_percent"])
    c1, c2 = st.columns(2)
    c1.markdown("**Most praised**")
    c1.write(", ".join(f"{a} ({n})" for a, n in s["top_praised"]) or "no aspect found yet")
    c2.markdown("**Most common complaints**")
    c2.write(", ".join(f"{a} ({n})" for a, n in s["top_complaints"]) or "no aspect found yet")
    if s["n_reviews_with_aspect_extraction"] < s["n_reviews"]:
        st.info(f"Aspect extraction results are currently available for "
                f"{s['n_reviews_with_aspect_extraction']} of {s['n_reviews']} reviews. "
                f"English text is available for {s['n_reviews_with_english_text']} reviews, "
                "but the remaining reviews still need aspect and entity extraction.")
    st.markdown("**Example reviews**")
    for k in ("negative", "positive"):
        ex = sub[sub.pred_sentiment == k].review_text.head(3).tolist()
        for e in ex:
            st.markdown(f"<span style='color:{COLORS[k]}'>●</span> {e}", unsafe_allow_html=True)
