"""Validation d'une annonce nettoyee : retourne la liste des raisons de rejet."""
import re
from datetime import date, timedelta

from src.nlp.skills_extractor import extract_skills

MIN_DESCRIPTION = 80
IT_RE = re.compile(
    r"\b(informatique|logiciel|software|d[ée]veloppeur|developer|d[ée]veloppement web|application (?:web|mobile)|"
    r"data|donn[ée]es|r[ée]seau|cyber|cloud|devops|ia|ai|plateforme|platform|iot|embarqu[ée]e?s?)\b", re.I)


def validate(ad, today=None, min_description=MIN_DESCRIPTION):
    today = today or date.today()
    reasons = []
    if len(ad["title"]) < 3:
        reasons.append("titre manquant")
    if not ad["source"]:
        reasons.append("source manquante")
    if not ad["description"]:
        reasons.append("description manquante")
    elif len(ad["description"]) < min_description:
        reasons.append("description trop courte")
    if ad["url"] and not re.match(r"^https?://\S+\.\S+", ad["url"]):
        reasons.append("URL invalide")
    if ad["posted_date"]:
        try:
            if date.fromisoformat(ad["posted_date"]) > today + timedelta(days=1):
                reasons.append("date dans le futur")
        except ValueError:
            reasons.append("date illisible")
    country = ad["country"].lower()
    if country:
        in_tunisia = country in ("tn", "tunisie", "tunisia")
    else:
        in_tunisia = "tunis" in f"{ad['location']} {ad['city']}".lower()
    if not in_tunisia:
        reasons.append("localisation hors Tunisie ou non precisee")
    return reasons


def looks_it(ad):
    """INDICATEUR heuristique (1/0), pas un motif de rejet : a verifier avant les statistiques."""
    text = f"{ad['title']} . {ad['description']}"
    return int(bool(IT_RE.search(text) or extract_skills(text)))
