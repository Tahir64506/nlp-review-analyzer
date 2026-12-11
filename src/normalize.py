"""Step 2: preprocessing and Roman Urdu spelling normalization.

clean_text(text)            lowercase, remove links, mentions, extra symbols, squeeze repeated letters
normalize_text(text, lang)  clean_text + map spelling variants to one common form
                            (only for Roman Urdu / mixed text, so English words are not touched)

Negation words such as "nahi", "na", "not", "no", "nahin" are never removed.
This file has no heavy imports so it can be copied into Colab as it is.
"""
import json
import re
from pathlib import Path

_MAP_PATH = Path(__file__).resolve().parents[1] / "data/processed/spelling_map.json"
_SMAP = None

URL = re.compile(r"(https?://\S+|www\.\S+)")
MENTION = re.compile(r"[@#]\w+")
KEEP = re.compile(r"[^a-z0-9؀-ۿ\s']")        # keep letters, digits, Urdu script, apostrophe
REPEAT = re.compile(r"(.)\1{2,}")                       # tarrrr -> tarr  (3+ same letters -> 2)

NEGATIONS = {"nahi", "nahin", "nai", "nhi", "na", "mat", "not", "no", "never", "nahi", "bilkul"}
# Variants that must not be rewritten because the map would change an English word.
_PROTECT = {"no", "not", "me", "he", "is", "to", "the", "in", "on", "at", "it", "i", "a", "so", "or", "of", "and",
            "my", "we", "be", "by", "do", "go", "up", "us", "am", "an", "as", "if", "ok", "was", "are", "for",
            # English words that the RUWV-NSR variants list would rewrite (found by checking which
            # variants appear 10+ times in English reviews of the training split)
            "have", "they", "use", "has", "such", "u", "must", "many", "who", "say", "half", "app", "sale",
            "our", "glass", "wise", "chat", "neat", "grey", "bar", "pay", "man", "pure"}


def load_map(path=None):
    global _SMAP
    if _SMAP is None or path is not None:
        p = Path(path) if path else _MAP_PATH
        _SMAP = json.loads(p.read_text(encoding="utf-8"))
    return _SMAP


def clean_text(text):
    t = str(text).lower()
    t = URL.sub(" ", t)
    t = MENTION.sub(" ", t)
    t = KEEP.sub(" ", t)
    t = REPEAT.sub(r"\1\1", t)
    return re.sub(r"\s+", " ", t).strip()


def normalize_text(text, lang="roman_urdu", smap=None):
    """lang is the lang_estimate value. Spelling map is applied to everything except pure English."""
    t = clean_text(text)
    if lang == "english":
        return t
    smap = smap if smap is not None else load_map()
    out = []
    for w in t.split():
        out.append(w if w in _PROTECT else smap.get(w, w))
    return " ".join(out)


if __name__ == "__main__":
    for s in ["Bohat ACHI quality hai!!! http://x.co", "buhat achha product, nahi liya tarrrrr", "Very good product"]:
        lang = "english" if s.startswith("Very") else "roman_urdu"
        print(repr(s), "->", repr(normalize_text(s, lang)))
