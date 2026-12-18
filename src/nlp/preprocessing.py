"""
preprocessing.py - Etape 2 : nettoyage et pretraitement des annonces (Member 2).

Entree : colonnes `title` / `description` de data/processed/cleaned_jobs.csv.
Structure des descriptions PFEBooks :

    Le sujet : ...
    Missions : ...
    Profil recherche : ... Competences et outils : Python, Docker, ...

Ce module :
  - normalise le texte (apostrophes, espaces, retours a la ligne),
  - decoupe en sections (sujet / missions / profil),
  - repere les lignes de competences explicites ("Competences et outils : ..."),
  - detecte la langue (fr / en / mixte),
  - fournit `fold()` et `tokenize()` utilises par l'extracteur (offsets conserves).

Toutes les fonctions travaillent sur des offsets de caracteres du texte normalise, ce qui permet
de garder une PREUVE (extrait de texte) pour chaque competence extraite.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter

# --------------------------------------------------------------------------- normalisation
_REPLACEMENTS = {
    "\u2019": "'", "\u2018": "'", "\u02bc": "'",      # apostrophes typographiques
    "\u201c": '"', "\u201d": '"',
    "\u00a0": " ", "\u202f": " ", "\u2009": " ",      # espaces insecables
    "\u200b": "", "\ufeff": "",                        # caracteres invisibles
    "\u2013": "-", "\u2014": "-",                      # tirets
}


def normalize_text(text) -> str:
    """Normalise apostrophes, espaces et retours a la ligne. Les accents sont conserves."""
    if text is None or (isinstance(text, float) and text != text):
        return ""
    s = unicodedata.normalize("NFC", str(text))
    for old, new in _REPLACEMENTS.items():
        s = s.replace(old, new)
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r" *\n *", "\n", s)
    s = re.sub(r"\n{2,}", "\n", s)
    return s.strip()


def flatten(text: str) -> str:
    """Une seule ligne (retours a la ligne -> espace)."""
    return re.sub(r"\s+", " ", text).strip()


def fold(text: str) -> str:
    """Supprime les accents SANS changer la longueur du texte (offsets preserves)."""
    out = []
    for ch in text:
        d = unicodedata.normalize("NFD", ch)
        out.append(d[0] if len(d) > 1 and unicodedata.combining(d[1]) else ch)
    return "".join(out)


# Un token = mot, avec '.' ou '-' a l'interieur (Node.js, scikit-learn, .NET), et + # (C++, C#).
# Le "/" separe les tokens : "CI/CD" -> ci, cd ; "C/C++" -> c, c++.
TOKEN_RE = re.compile(r"\.?[\w+#]+(?:[.\-][\w+#]+)*")


def tokenize(text: str):
    """Retourne [(debut, fin), ...] des tokens (sur un texte deja 'folded' ou non)."""
    return [(m.start(), m.end()) for m in TOKEN_RE.finditer(text)]


# --------------------------------------------------------------------------- sections
SECTION_RE = re.compile(r"(?i)(?<![\w])(Le sujet|Missions?|Profil recherché)\s*:\s*")
_SECTION_NAMES = {"le sujet": "sujet", "mission": "missions", "missions": "missions",
                  "profil recherché": "profil"}


def split_sections(norm: str):
    """Liste de (nom, debut, fin) en offsets du texte normalise.
    Noms : 'sujet', 'missions', 'profil' (ou 'texte' si aucun marqueur)."""
    marks = list(SECTION_RE.finditer(norm))
    if not marks:
        return [("texte", 0, len(norm))]
    out = []
    if marks[0].start() > 0:
        out.append(("texte", 0, marks[0].start()))
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(norm)
        out.append((_SECTION_NAMES[m.group(1).lower()], m.end(), end))
    return out


def section_of(offset: int, sections) -> str:
    for name, s, e in sections:
        if s <= offset < e:
            return name
    return "texte"


# --------------------------------------------------------------------------- ligne de competences
SKILLS_HEADER_RE = re.compile(
    r"(?i)(Compétences et outils|Compétences requises|Technologies et outils|Outils et technologies|"
    r"Outils et méthodes|Environnement technique proposé|Environnement technique|Stack technique|"
    r"Technologies|Stack|Outils|Environnement)\s*:\s*"
)
_LINE_END_RE = re.compile(r"\s\.\s|\n")   # les items PFEBooks sont separes par " . "


def find_skills_lines(norm: str):
    """Offsets (debut, fin) des listes de competences explicites (apres 'Competences et outils :' ...)."""
    spans = []
    for m in SKILLS_HEADER_RE.finditer(norm):
        start = m.end()
        e = _LINE_END_RE.search(norm, start)
        end = e.start() if e else len(norm)
        if end > start:
            spans.append((start, end))
    return spans


_ITEM_SEP_RE = re.compile(r"\s*(?:,|;|\(|\)|\s/\s|\s·\s|\n|\bou\b|\bet\b)\s*", re.I)


def split_items(norm: str, spans):
    """Decoupe les lignes de competences en items : [(debut, fin, texte), ...]."""
    items = []
    for ls, le in spans:
        line = norm[ls:le]
        pos = 0
        pieces = []
        for m in _ITEM_SEP_RE.finditer(line):
            pieces.append((pos, m.start()))
            pos = m.end()
        pieces.append((pos, len(line)))
        for a, b in pieces:
            txt = line[a:b].strip()
            if txt:
                items.append((ls + a, ls + b, txt))
    return items


# --------------------------------------------------------------------------- langue
_FR = {"le", "la", "les", "des", "du", "de", "et", "en", "pour", "une", "un", "au", "aux", "avec",
       "dans", "sur", "par", "est", "sont", "qui", "que", "ou", "à", "ce", "cette", "ses", "leurs"}
_EN = {"the", "and", "of", "for", "to", "with", "in", "on", "by", "is", "are", "that", "this",
       "from", "as", "your", "our", "you", "will", "we"}


def detect_language(text: str) -> str:
    """'fr', 'en', 'mixte' ou 'inconnu' (heuristique par mots courants)."""
    words = re.findall(r"[a-zA-ZÀ-ÿ]+", (text or "").lower())
    fr = sum(w in _FR for w in words)
    en = sum(w in _EN for w in words)
    if fr + en < 4:
        return "inconnu"
    ratio = fr / (fr + en)
    return "fr" if ratio >= 0.75 else "en" if ratio <= 0.25 else "mixte"


# --------------------------------------------------------------------------- entreprise
_COMPANY_RE = re.compile(r"Le sujet\s*:\s*(.+?)(?:\s+propose|\s+recrute|\s+en Tunisie|,)")


def extract_company(norm: str) -> str:
    m = _COMPANY_RE.search(norm)
    name = m.group(1).strip() if m else ""
    return name if 0 < len(name) <= 60 else ""


# --------------------------------------------------------------------------- API principale
def preprocess_job(title, description) -> dict:
    """Retourne title_clean, description_clean, sections, skills_line, langues, entreprise."""
    t = normalize_text(title)
    norm = normalize_text(description)
    sections = split_sections(norm) if norm else []
    spans = find_skills_lines(norm)
    desc_flat = flatten(norm)
    return {
        "title_clean": flatten(t),
        "description_clean": desc_flat,
        "section_sujet": flatten(" ".join(norm[s:e] for n, s, e in sections if n == "sujet")),
        "section_missions": flatten(" ".join(norm[s:e] for n, s, e in sections if n == "missions")),
        "section_profil": flatten(" ".join(norm[s:e] for n, s, e in sections if n == "profil")),
        "skills_line": " | ".join(flatten(norm[s:e]) for s, e in spans),
        "has_skills_line": bool(spans),
        "language": detect_language(desc_flat),
        "title_language": detect_language(t),
        "company": extract_company(norm),
        "n_chars": len(desc_flat),
        "n_words": len(desc_flat.split()),
    }


# --------------------------------------------------------------------------- aide EDA
_STOP = _FR | _EN | {"d", "l", "s", "qu", "plus", "ainsi", "afin", "être", "etre", "leur", "sa",
                     "son", "se", "ne", "pas", "aux", "est", "mise", "place", "sujet", "missions",
                     "profil", "recherché", "niveau", "pfe", "stage", "tunisie", "tunis"}


def top_words(texts, n=50):
    """Mots les plus frequents (sans mots vides) - pour decouvrir des termes a ajouter a la taxonomie."""
    c = Counter()
    for t in texts:
        for w in re.findall(r"[A-Za-zÀ-ÿ][\w+#.\-]{1,}", t):
            wl = w.lower().strip(".-")
            if wl not in _STOP and len(wl) > 2:
                c[wl] += 1
    return c.most_common(n)