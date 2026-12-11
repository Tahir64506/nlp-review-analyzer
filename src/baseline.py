"""Step 4a: TF-IDF + Logistic Regression baseline, with and without Roman Urdu normalization.

Both variants use the same split, word 1-2 grams and class weights. C is chosen on the validation
split only; the test split is scored once per variant.

Writes:
  results/baseline_metrics.json
  results/baseline_predictions.csv      id, split, true, pred_raw, pred_norm (+ probabilities of best variant)
  results/fig_cm_baseline_raw.png, fig_cm_baseline_norm.png
  models/tfidf_lr_norm.joblib, models/tfidf_lr_raw.joblib
"""
import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from normalize import clean_text, load_map, normalize_text  # noqa: E402

LABELS = ["negative", "neutral", "positive"]
RES, MOD = ROOT / "results", ROOT / "models"
RES.mkdir(exist_ok=True)
MOD.mkdir(exist_ok=True)

d = pd.read_csv(ROOT / "data/processed/daraz_reviews.csv")
smap = load_map()
d["x_raw"] = d.review_text.map(clean_text)
d["x_norm"] = [normalize_text(t, l, smap) for t, l in zip(d.review_text, d.lang_estimate)]
tr, va, te = (d[d.split == s] for s in ("train", "val", "test"))


def make(C):
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("lr", LogisticRegression(C=C, class_weight="balanced", max_iter=2000, random_state=42)),
    ])


def scores(y, p):
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, labels=LABELS, zero_division=0)
    return {
        "accuracy": round(accuracy_score(y, p), 4),
        "macro_precision": round(float(pr.mean()), 4),
        "macro_recall": round(float(rc.mean()), 4),
        "macro_f1": round(f1_score(y, p, average="macro", labels=LABELS), 4),
        "per_class": {l: {"precision": round(float(a), 4), "recall": round(float(b), 4), "f1": round(float(c), 4)}
                      for l, a, b, c in zip(LABELS, pr, rc, f1)},
    }


out = {"majority_class_accuracy_test": round(float((te.sentiment == "positive").mean()), 4)}
preds = d[["id", "split", "source", "lang_estimate", "sentiment"]].rename(columns={"sentiment": "true"}).copy()

for name, col in [("raw", "x_raw"), ("norm", "x_norm")]:
    best = None
    grid = {}
    for C in [0.3, 1, 3, 10, 30]:
        m = make(C).fit(tr[col], tr.sentiment)
        f1v = f1_score(va.sentiment, m.predict(va[col]), average="macro", labels=LABELS)
        grid[C] = round(f1v, 4)
        if best is None or f1v > best[0]:
            best = (f1v, C, m)
    _, C, model = best
    p = model.predict(te[col])
    res = scores(te.sentiment, p)
    res["best_C"] = C
    res["val_macro_f1_by_C"] = grid
    # score by language group
    res["by_language"] = {}
    for lang, g in te.groupby("lang_estimate"):
        gp = model.predict(g[col])
        res["by_language"][lang] = {"n": len(g), "accuracy": round(accuracy_score(g.sentiment, gp), 4),
                                    "macro_f1": round(f1_score(g.sentiment, gp, average="macro", labels=LABELS), 4)}
    out[name] = res
    joblib.dump(model, MOD / f"tfidf_lr_{name}.joblib")
    preds[f"pred_{name}"] = model.predict(d[col])
    if name == "norm":
        proba = model.predict_proba(d[col])
        for i, l in enumerate(model.classes_):
            preds[f"p_{l}"] = proba[:, i].round(4)
    cm = confusion_matrix(te.sentiment, p, labels=LABELS)
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(3), LABELS, rotation=30)
    ax.set_yticks(range(3), LABELS)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"TF-IDF + LR ({'with' if name == 'norm' else 'without'} normalization)")
    fig.tight_layout()
    fig.savefig(RES / f"fig_cm_baseline_{name}.png", dpi=200)
    plt.close(fig)

(RES / "baseline_metrics.json").write_text(json.dumps(out, indent=2))
preds.to_csv(RES / "baseline_predictions.csv", index=False)
print(json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk in
                  ("accuracy", "macro_precision", "macro_recall", "macro_f1", "best_C")}) for k, v in out.items()}, indent=1))
