"""
normalisation.py - Nettoyage et normalisation des noms de compétences.

Pourquoi : « Pandas », « pandas » et « PANDAS » doivent compter comme UNE seule compétence,
et « ML » doit être reconnu comme « Machine Learning ». Sans cette étape, une compétence que
l'étudiant possède déjà apparaîtrait à tort comme « manquante ».

Règle du cahier des charges : on ne DEVINE rien. Un nom est remplacé par son nom canonique
uniquement si la taxonomie du Membre 2 (NLP) le reconnaît ; sinon on le garde tel quel.
"""
import ast
import re
from functools import lru_cache

try:  # taxonomie du Membre 2 : noms canoniques + alias FR/EN
    from src.nlp.skills_extractor import extract_skills
except ImportError:  # le module reste utilisable seul (comparaison insensible à la casse)
    extract_skills = None


def cle(competence):
    """Clé de comparaison : espaces superflus supprimés, insensible à la casse."""
    return " ".join(str(competence).split()).casefold()


@lru_cache(maxsize=None)
def _canonique(texte):
    if extract_skills is None:
        return texte
    try:
        trouvees = extract_skills(texte)
    except Exception:  # une erreur d'extraction ne doit jamais bloquer l'analyse
        return texte
    for nom in trouvees:  # ex. « SQL Server » -> « SQL Server » (et non « SQL »)
        if cle(nom) == cle(texte):
            return nom
    if len(trouvees) == 1:  # ex. « ML » -> « Machine Learning »
        return trouvees[0]
    return texte


def nom_canonique(competence):
    """Nom canonique d'une compétence (ex. 'Pandas' -> 'pandas', 'ML' -> 'Machine Learning')."""
    texte = " ".join(str(competence).split())
    return _canonique(texte) if texte else ""


def lire_competences(valeur):
    """
    Transforme une valeur en liste de compétences propres, sans doublons, dans l'ordre.

    Accepte : une liste, un tuple, un ensemble, ou un texte du type
    "Python; SQL", "Python, SQL", "Python|SQL", "['Python', 'SQL']".
    Les valeurs vides ou NaN (pandas) donnent une liste vide.
    """
    if valeur is None or isinstance(valeur, float):  # float : NaN venant de pandas
        return []
    if isinstance(valeur, (list, tuple, set, frozenset)):
        elements = list(valeur)
    else:
        texte = str(valeur).strip()
        if not texte:
            return []
        elements = None
        if texte[0] in "[(":
            try:
                elements = list(ast.literal_eval(texte))
            except (ValueError, SyntaxError):
                elements = None
        if elements is None:
            elements = re.split(r"[;,|]", texte.strip("[]()"))

    resultat, vues = [], set()
    for element in elements:
        nom = " ".join(str(element).strip().strip("'\"").split())
        if nom and cle(nom) not in vues:
            vues.add(cle(nom))
            resultat.append(nom)
    return resultat
