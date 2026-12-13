"""Empreintes pour la deduplication."""
import hashlib
import json
import re
import unicodedata


def normalize(text):
    s = unicodedata.normalize("NFKD", text or "")
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    # + et # sont conserves : "C", "C++" et "C#" doivent rester differents
    return " ".join(re.sub(r"[^\w+#]+", " ", s).split())


def _sha(*parts):
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()


def content_hash(ad):
    """Doublon EXACT (apres normalisation) : titre + entreprise + lieu + description."""
    return _sha(*(normalize(ad[k]) for k in ("title", "company", "description")),
                normalize(ad["city"] or ad["location"]))


def title_company_key(ad):
    """QUASI-doublon possible : meme titre et meme entreprise. Signale, jamais supprime."""
    if not ad["company"]:
        return ""
    return _sha(normalize(ad["title"]), normalize(ad["company"]))


def record_hash(ad):
    """Detecte toute modification d'une annonce deja connue."""
    keys = ("title", "company", "description", "city", "country", "location",
            "posted_date", "offer_type", "job_types", "stage_location")
    return _sha(*(ad.get(k, "") for k in keys))


def raw_hash(raw):
    return _sha(json.dumps(raw, sort_keys=True, ensure_ascii=False))
