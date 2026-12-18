"""
skill_normalizer.py - noms canoniques des competences (Member 2).

Charge `skills_taxonomy.json` (source unique de verite) et convertit n'importe quelle ecriture
("postgres", "PowerBI", "scikit learn"...) vers le nom canonique ("PostgreSQL", "Power BI", "scikit-learn").
Utilisable aussi par le Membre 4 pour normaliser les competences declarees par l'etudiant.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from .preprocessing import fold, tokenize

TAXONOMY_PATH = Path(__file__).with_name("skills_taxonomy.json")


@lru_cache(maxsize=1)
def load_taxonomy() -> dict:
    with open(TAXONOMY_PATH, encoding="utf-8") as f:
        return json.load(f)


def alias_key(text: str) -> str:
    """Cle de comparaison : sans accents, minuscules, tokens separes par un espace."""
    f = fold(text)
    return " ".join(f[s:e].lower() for s, e in tokenize(f))


@lru_cache(maxsize=1)
def _lookup():
    tax = load_taxonomy()
    names, ci, cs = {}, {}, {}
    for s in tax["skills"]:
        names.setdefault(alias_key(s["name"]), s["name"])
        for al in s["aliases"]:
            ci.setdefault(alias_key(al), s["name"])
        for al in s["case_sensitive_aliases"]:
            cs.setdefault(al, s["name"])
    return names, ci, cs


def normalize_skill(raw: str):
    """Nom canonique de `raw`, ou None si la competence est inconnue de la taxonomie."""
    if not raw or not str(raw).strip():
        return None
    s = str(raw).strip()
    names, ci, cs = _lookup()
    if s in cs:
        return cs[s]
    k = alias_key(s)
    return names.get(k) or ci.get(k)


def normalize_skills(raw_skills, keep_unknown: bool = False) -> list:
    """Normalise une liste, supprime les doublons en gardant l'ordre."""
    out = []
    for r in raw_skills or []:
        c = normalize_skill(r) or (str(r).strip() if keep_unknown else None)
        if c and c not in out:
            out.append(c)
    return out


def skill_category(name: str):
    for s in load_taxonomy()["skills"]:
        if s["name"] == name:
            return s["category"]
    return None