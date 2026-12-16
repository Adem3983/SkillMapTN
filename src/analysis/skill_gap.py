"""
skill_gap.py - Écart de compétences entre un étudiant et le marché de son métier cible.

Méthode (docs/methodologie_skill_gap.md) :
  1. sélectionner les annonces de la catégorie visée ;
  2. compter, pour chaque compétence, le nombre d'annonces qui la mentionnent ;
  3. retirer les compétences DÉCLARÉES par l'étudiant (aucune maîtrise inférée) : le reste est le gap ;
  4. classer les compétences manquantes par demande décroissante.

Les champs des résultats suivent docs/data_dictionary.md (skill, market_demand, gap_status).
"""
from .market import demande_competences, filtrer_par_categorie
from .normalisation import cle, lire_competences, nom_canonique


def _lire_profil(profil):
    """Accepte les clés du dictionnaire de données ou celles du prototype."""
    cible = profil.get("target_category") or profil.get("metier_cible") or ""
    brut = profil.get("declared_skills")
    if brut is None:
        brut = profil.get("competences")
    return cible, lire_competences(brut)


def calculer_skill_gap(profil, offres, categorie=None):
    """
    profil  : {"target_category": "Data & BI", "declared_skills": ["Python", "SQL"]}
              (ou {"metier_cible": ..., "competences": [...]})
    offres  : liste d'offres (voir market.py)

    Retourne un dictionnaire :
      category, total_offers, status ("ok" | "insufficient_data"), message,
      missing  : compétences manquantes, classées par priorité (priority = 1, 2, ...),
      present  : compétences demandées que l'étudiant possède déjà,
      declared_not_in_offers : compétences déclarées qui n'apparaissent dans aucune annonce
                               (pas forcément inutiles : à afficher sans les juger).
    """
    cible, declarees = _lire_profil(profil)
    categorie = categorie or cible or None
    total = len(filtrer_par_categorie(offres, categorie))
    demande = demande_competences(offres, categorie)

    resultat = {
        "category": categorie or "",
        "total_offers": total,
        "status": "ok",
        "message": "",
        "missing": [],
        "present": [],
        "declared_not_in_offers": [],
    }
    if total == 0 or not demande:
        resultat["status"] = "insufficient_data"
        resultat["message"] = "Données insuffisantes"
        return resultat

    possedees = {cle(nom_canonique(c)) for c in declarees}
    for ligne in demande:
        if cle(ligne["skill"]) in possedees:
            resultat["present"].append({**ligne, "gap_status": "present"})
        else:
            resultat["missing"].append({**ligne, "gap_status": "missing"})
    for rang, ligne in enumerate(resultat["missing"], start=1):
        ligne["priority"] = rang

    vues = {cle(ligne["skill"]) for ligne in demande}
    resultat["declared_not_in_offers"] = [
        nom_canonique(c) for c in declarees if cle(nom_canonique(c)) not in vues
    ]
    return resultat


def formater_recommandations(resultat, n=5):
    """Phrases prêtes à afficher, toujours avec le numérateur et le dénominateur (ex. 5/10)."""
    if resultat["status"] != "ok":
        return [resultat["message"]]
    return [
        f"{l['priority']}. {l['skill']} : {l['annonces']}/{l['total']} annonces "
        f"({l['market_demand'] * 100:.0f} %)"
        for l in resultat["missing"][:n]
    ]


# --------------------------------------------------------------------------- contrat agent
def calculate_skill_gap(student_skills, demanded_skills):
    """
    Interface du Membre 4 pour l'agent (INTEGRATION_CONTRACTS.md).

    Compare deux listes de compétences (comparaison normalisée : Pandas = pandas, ML = Machine Learning).
    Retourne {"missing_skills": [...], "matched_skills": [...]}, dans l'ordre de demanded_skills.
    """
    possedees = {cle(nom_canonique(c)) for c in lire_competences(student_skills)}
    manquantes, acquises, vues = [], [], set()
    for brute in lire_competences(demanded_skills):
        nom = nom_canonique(brute)
        if cle(nom) in vues:
            continue
        vues.add(cle(nom))
        (acquises if cle(nom) in possedees else manquantes).append(nom)
    return {"missing_skills": manquantes, "matched_skills": acquises}
