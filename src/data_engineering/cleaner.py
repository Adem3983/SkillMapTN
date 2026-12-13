"""Nettoyage d'UNE annonce. Fonction pure : n'invente aucune valeur."""
import html
import re
import unicodedata
from datetime import date

from bs4 import BeautifulSoup

from src.data_engineering.scrapers.pfebooks_parser import scrub_pii

FIELDS = ("source", "url", "title", "company", "description", "city", "country", "location",
          "posted_date", "date_precision", "offer_type", "job_types", "stage_location", "first_seen")
TAG_RE = re.compile(r"</?(?:p|br|div|ul|ol|li|strong|b|i|em|span|a|h[1-6])\b[^>]*>", re.I)


def clean_line(value):
    s = unicodedata.normalize("NFC", str(value or "")).replace(" ", " ")
    return re.sub(r"\s+", " ", s).strip()


def clean_block(value):
    """Texte long : retire le HTML, garde un paragraphe par ligne."""
    s = html.unescape(str(value or ""))
    if TAG_RE.search(s):
        s = BeautifulSoup(s, "html.parser").get_text("\n")
    return "\n".join(line for line in (clean_line(x) for x in s.splitlines()) if line)


def clean_date(value):
    """AAAA-MM-JJ ou JJ/MM/AAAA -> AAAA-MM-JJ. Illisible : texte conserve (le validateur le rejette)."""
    s = clean_line(value)
    if not s:
        return ""
    m = re.match(r"^(\d{4})-(\d{2})-(\d{2})(?:$|[T ])", s)
    if m:
        y, mo, d = m.groups()
    else:
        m = re.match(r"^(\d{1,2})/(\d{1,2})/(\d{4})$", s)
        if not m:
            return s
        d, mo, y = m.groups()
    try:
        return date(int(y), int(mo), int(d)).isoformat()
    except ValueError:
        return s


def offer_type(raw_type, job_types, title, source):
    explicit = clean_line(raw_type).lower()
    if explicit in ("emploi", "stage", "pfe"):
        return explicit
    text = f"{job_types} {title}".lower()
    if source == "pfebooks" or re.search(r"\bpfe\b", text):
        return "pfe"
    if re.search(r"\b(stage|stagiaire|internship|intern)\b", text):
        return "stage"
    return "inconnu"


def clean(raw):
    """Retourne une nouvelle annonce nettoyee ; `raw` n'est pas modifie."""
    ad = {k: clean_line(raw.get(k)) for k in FIELDS}
    ad["description"] = clean_block(raw.get("description"))
    for key in ("title", "company", "description", "stage_location"):
        ad[key] = scrub_pii(html.unescape(ad[key]))
    ad["posted_date"] = clean_date(ad["posted_date"])
    ad["first_seen"] = clean_date(ad["first_seen"])
    ad["country"] = ad["country"].upper() if len(ad["country"]) == 2 else ad["country"]
    ad["offer_type"] = offer_type(ad["offer_type"], ad["job_types"], ad["title"], ad["source"])
    return ad


def mask_raw(raw):
    """Masque emails/telephones AVANT tout stockage, y compris dans les donnees brutes."""
    return {k: (v if k == "url" or not isinstance(v, str) else scrub_pii(v)) for k, v in raw.items()}
