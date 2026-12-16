"""
market.py - Analyse du marché : combien d'annonces demandent quelle compétence ?

Définition (docs/methodologie_skill_gap.md) :
    demande(compétence, catégorie) = nb d'annonces de la catégorie qui la mentionnent
                                     ÷ nb total d'annonces analysées de la catégorie

Une annonce compte UNE seule fois par compétence, même si la compétence y apparaît plusieurs fois.
Les annonces sans compétence détectée restent dans le total (elles ont été analysées).
Tous les calculs sont faits par du code déterministe, jamais par le LLM.

Format d'une « offre » utilisé dans tout le module :
    {"job_id": "001", "title": "...", "category": "Data & BI", "skills": ["Python", "SQL"]}
"""
import csv
from collections import Counter

from .normalisation import cle, extract_skills, lire_competences, nom_canonique

CATEGORIES = (
    "Data & BI",
    "Software Development",
    "Systems & Networks",
    "Cloud / DevOps / Cybersecurity",
)


# --------------------------------------------------------------------------- chargement
def charger_offres_csv(chemin, colonne_competences="skills"):
    """Lit data/processed/jobs_with_skills.csv (Membre 2) et renvoie une liste d'offres."""
    offres = []
    with open(chemin, newline="", encoding="utf-8-sig") as fichier:
        for ligne in csv.DictReader(fichier):
            categorie = ligne.get("category") or ligne.get("predicted_category") or ""
            offres.append({
                "job_id": ligne.get("job_id", ""),
                "title": ligne.get("title", ""),
                "category": categorie,
                "skills": lire_competences(ligne.get(colonne_competences)),
            })
    return offres


def offres_depuis_jobs(jobs, categories=None):
    """
    Construit les offres directement depuis get_job_data() (Membre 1), en appliquant l'extracteur
    du Membre 2. Sert à avancer sans attendre jobs_with_skills.csv.

    categories : résultat optionnel de classify_jobs() -> [{"job_id": ..., "category": ...}].
    """
    if extract_skills is None:
        raise RuntimeError(
            "src.nlp.skills_extractor est introuvable : lancez Python depuis la racine du dépôt."
        )
    categorie_par_id = {c["job_id"]: c["category"] for c in (categories or [])}
    offres = []
    for job in jobs:
        texte = f"{job.get('title', '')}. {job.get('description', '')}"
        offres.append({
            "job_id": job.get("job_id", ""),
            "title": job.get("title", ""),
            "category": categorie_par_id.get(job.get("job_id"), ""),
            "skills": extract_skills(texte),
        })
    return offres


# --------------------------------------------------------------------------- calculs
def filtrer_par_categorie(offres, categorie=None):
    """Offres d'une catégorie ; sans catégorie, toutes les offres (marché global)."""
    if not categorie:
        return list(offres)
    return [o for o in offres if cle(o.get("category", "")) == cle(categorie)]


def _compter(offres):
    compteur, noms = Counter(), {}
    for offre in offres:
        deja_vues = set()
        for brute in lire_competences(offre.get("skills")):
            nom = nom_canonique(brute)
            k = cle(nom)
            if k in deja_vues:
                continue
            deja_vues.add(k)
            compteur[k] += 1
            noms.setdefault(k, nom)
    return compteur, noms


def demande_competences(offres, categorie=None, top=None):
    """
    Demande de chaque compétence, triée par nombre d'annonces décroissant (égalité : ordre alphabétique).

    Retourne une liste de {"skill", "annonces", "total", "market_demand"} où market_demand est
    une proportion entre 0 et 1 (ex. 0.5 pour 5 annonces sur 10).
    """
    selection = filtrer_par_categorie(offres, categorie)
    total = len(selection)
    compteur, noms = _compter(selection)
    lignes = [
        {"skill": noms[k], "annonces": n, "total": total, "market_demand": round(n / total, 4)}
        for k, n in compteur.items()
    ]
    lignes.sort(key=lambda ligne: (-ligne["annonces"], ligne["skill"].casefold()))
    return lignes[:top] if top else lignes


def frequences_competences(offres, categorie=None):
    """{compétence: nombre d'annonces} - le format attendu par analyze_market()."""
    return {l["skill"]: l["annonces"] for l in demande_competences(offres, categorie)}


# --------------------------------------------------------------------------- contrat agent
def analyze_market(skills, total_jobs=None, top_n=10):
    """
    Interface du Membre 4 pour l'agent (INTEGRATION_CONTRACTS.md).

    skills     : {compétence: fréquence}
    total_jobs : nombre d'annonces analysées. Le contrat ne transmet que les fréquences ;
                 à défaut, on utilise la plus grande fréquence, qui est un MINIMUM
                 (au moins autant d'annonces que la compétence la plus citée).
                 -> à confirmer avec Ahlem : passer len(offres) quand c'est possible.
    top_n      : nombre de compétences renvoyées.
    """
    classement = sorted(skills.items(), key=lambda kv: (-kv[1], kv[0].casefold()))
    plus_demandees = [nom for nom, freq in classement[:top_n] if freq > 0]
    if total_jobs is None:
        total_jobs = max(skills.values(), default=0)
    return {"most_demanded_skills": plus_demandees, "total_jobs": int(total_jobs)}
