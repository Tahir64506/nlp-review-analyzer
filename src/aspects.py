"""Step 5: aspect extraction on English text (original English reviews or the Marian translation).

For each noun that belongs to a seller-facing aspect group (quality, price, size, delivery, packaging, ...)
the code finds the opinion word next to it (adjective modifier, or adjective after "is/was/looks", or the
nearest adjective within 3 words) and takes the sentiment of the clause with VADER, flipping it for negation.

extract_aspects(text) -> list of {"aspect": "delivery", "noun": "delivery", "opinion": "late", "sentiment": "negative"}
"""
import re

import spacy
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

_nlp = None
_vader = SentimentIntensityAnalyzer()

ASPECTS = {
    "quality": {"quality", "material", "fabric", "stitching", "build", "finish", "durability", "texture", "work",
                "performance", "condition", "stitch", "sole", "zip", "zipper", "cloth", "leather", "plastic"},
    "price": {"price", "cost", "value", "money", "rate", "deal", "worth", "pricing", "discount", "budget"},
    "size": {"size", "fit", "fitting", "length", "width", "height", "weight", "sizing"},
    "delivery": {"delivery", "shipping", "shipment", "courier", "parcel", "arrival", "dispatch", "time", "day", "days"},
    "packaging": {"packaging", "packing", "package", "box", "wrapping", "wrap", "packet", "seal"},
    "seller_service": {"seller", "service", "support", "response", "refund", "return", "replacement", "customer",
                       "warranty", "store"},
    "color": {"color", "colour", "shade", "design", "look", "appearance"},
    "authenticity": {"original", "copy", "fake", "genuine", "authenticity", "picture", "pic", "pics", "photo", "image"},
}
NOUN2ASPECT = {n: a for a, ns in ASPECTS.items() for n in ns}
# "day"/"time" only count when the clause also mentions delivery words
_NEEDS_DELIVERY_CONTEXT = {"time", "day", "days"}
_DELIVERY_CONTEXT = {"deliver", "delivered", "delivery", "arrived", "received", "came", "shipping", "courier", "ship"}
_SPLIT = re.compile(r"\bbut\b|\bhowever\b|\balthough\b|\bthough\b|\bwhile\b|[.;!?\n]+", re.I)


def nlp():
    global _nlp
    if _nlp is None:
        _nlp = spacy.load("en_core_web_sm", disable=["lemmatizer"] if False else [])
    return _nlp


# Opinion words that VADER does not score, or scores wrongly, for shopping reviews.
DOMAIN = {
    "fast": 0.5, "quick": 0.5, "prompt": 0.5, "timely": 0.5, "early": 0.4, "express": 0.3, "reasonable": 0.5,
    "affordable": 0.5, "cheap": 0.3, "original": 0.5, "genuine": 0.5, "perfect": 0.7, "sturdy": 0.5, "durable": 0.5,
    "slow": -0.5, "late": -0.5, "delayed": -0.5, "expensive": -0.5, "costly": -0.5, "high": -0.3, "overpriced": -0.6,
    "tight": -0.4, "loose": -0.4, "damaged": -0.6, "broken": -0.6, "torn": -0.6, "fake": -0.7, "duplicate": -0.6,
    "defective": -0.7, "faulty": -0.7, "wrong": -0.5, "flimsy": -0.5, "cheaply": -0.4, "worst": -0.8, "poor": -0.6,
    "bad": -0.6, "useless": -0.7, "rude": -0.6,
}


def _opinion_score(word):
    w = word.lower()
    return DOMAIN[w] if w in DOMAIN else _vader.polarity_scores(w)["compound"]


def _label(score):
    return "positive" if score >= 0.05 else "negative" if score <= -0.05 else "neutral"


def _clause_sentiment(clause_text):
    return _vader.polarity_scores(clause_text)["compound"]


def extract_from_doc(doc):
    out, seen = [], set()
    # clause boundaries by character offset
    cuts = [0] + [m.end() for m in _SPLIT.finditer(doc.text)] + [len(doc.text)]
    clauses = [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1) if cuts[i + 1] > cuts[i]]

    def clause_of(tok):
        for a, b in clauses:
            if a <= tok.idx < b:
                return doc.text[a:b], a, b
        return doc.text, 0, len(doc.text)

    for tok in doc:
        if tok.pos_ not in ("NOUN", "PROPN") or tok.lemma_.lower() not in NOUN2ASPECT:
            continue
        noun = tok.lemma_.lower()
        ctext, a, b = clause_of(tok)
        if noun in _NEEDS_DELIVERY_CONTEXT and not (set(re.findall(r"[a-z]+", ctext.lower())) & _DELIVERY_CONTEXT):
            continue
        # opinion word: adjective modifier, predicate adjective, or nearest adjective within 3 words
        opinion = None
        for ch in tok.children:
            if ch.dep_ == "amod" and ch.pos_ == "ADJ":
                opinion = ch
                break
        if opinion is None and tok.head.pos_ in ("AUX", "VERB"):
            for ch in tok.head.children:
                if ch.dep_ in ("acomp", "attr", "advmod", "oprd") and ch.pos_ == "ADJ":
                    opinion = ch
                    break
        if opinion is None:
            near = [t for t in doc[max(0, tok.i - 3): tok.i + 4] if t.pos_ == "ADJ" and a <= t.idx < b]
            opinion = min(near, key=lambda t: abs(t.i - tok.i)) if near else None
        score = _clause_sentiment(ctext)
        # opinion word score is stronger evidence than the whole clause
        if opinion is not None:
            ow = _opinion_score(opinion.text)
            if abs(ow) >= 0.05:
                score = ow
            negated = any(c.dep_ == "neg" for c in opinion.children) or any(c.dep_ == "neg" for c in opinion.head.children)
            if negated:
                score = -score if score != 0 else -0.1
        aspect = NOUN2ASPECT[noun]
        key = (aspect, opinion.i if opinion is not None else -1)
        if key in seen:
            continue
        seen.add(key)
        out.append({"aspect": aspect, "noun": noun, "opinion": opinion.text.lower() if opinion is not None else None,
                    "sentiment": _label(score)})
    return out


def extract_aspects(text):
    return extract_from_doc(nlp()(str(text)))


def extract_many(texts, batch_size=256):
    return [extract_from_doc(d) for d in nlp().pipe([str(t) for t in texts], batch_size=batch_size)]


if __name__ == "__main__":
    for s in ["Very fast delivery but the packing was poor.", "Quality is not good, price is too high.",
              "Size is perfect and the color is lovely", "Received within 3 days. Nice packaging."]:
        print(s, "->", extract_aspects(s))
