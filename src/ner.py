"""Step 6: named entities on English text with a pretrained spaCy model (en_core_web_sm).

Labels are grouped into the three kinds the project needs:
  ORG -> brand, PRODUCT -> product, GPE/LOC/FAC -> city (place)
"""
from aspects import nlp

KIND = {"ORG": "brand", "PRODUCT": "product", "GPE": "city", "LOC": "city", "FAC": "city"}


import re

from aspects import NOUN2ASPECT

# Pakistani cities that the English model often tags as ORG or misses in lowercase text.
CITIES = {"karachi", "lahore", "islamabad", "rawalpindi", "peshawar", "quetta", "faisalabad", "multan", "hyderabad",
          "sialkot", "gujranwala", "sukkur", "abbottabad", "gujrat", "sargodha", "bahawalpur", "mardan", "sahiwal",
          "larkana", "okara", "jhelum", "mirpur", "muzaffarabad", "gilgit", "swat"}
# Words the small model wrongly tags as organizations in informal reviews.
NOT_ENTITIES = {"alhamdulillah", "inshallah", "mashallah", "nice", "awesome", "buy", "time", "recommended", "good",
                "thanks", "thank", "size", "quality", "ok", "xl", "usb", "rgb", "ac", "un", "wow", "love", "best"}


def _valid(text):
    t = text.strip().lower()
    return bool(re.search(r"[a-z]", t)) and len(t) > 1 and t not in NOT_ENTITIES and t not in NOUN2ASPECT


def entities_from_doc(doc):
    seen, out = set(), []
    for e in doc.ents:
        kind = KIND.get(e.label_)
        if kind is None or not _valid(e.text):
            continue
        if e.text.lower() in CITIES:
            kind = "city"
        key = (e.text.lower(), kind)
        if key not in seen:
            seen.add(key)
            out.append({"text": e.text, "kind": kind, "spacy_label": e.label_})
    # lowercase city names the model did not tag at all
    for m in re.finditer(r"[A-Za-z]+", doc.text):
        w = m.group(0).lower()
        if w in CITIES and (w, "city") not in seen:
            seen.add((w, "city"))
            out.append({"text": m.group(0), "kind": "city", "spacy_label": "GAZETTEER"})
    return out


def extract_entities(text):
    return entities_from_doc(nlp()(str(text)))


if __name__ == "__main__":
    print(extract_entities("I bought this Samsung phone from Daraz and it reached Lahore in two days."))
