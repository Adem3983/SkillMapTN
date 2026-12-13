"""Interface du Module 1 vers le reste du projet (contrats de docs/integration_guide.md).

Le pipeline de collecte (monitor.py) alimente la base SQLite ``data/raw/skillmap.db``.
Ce module expose cette base sous la forme attendue par les autres modules :

* ``get_job_data()``        -> liste de dictionnaires (contrat de src/agents/INTEGRATION_CONTRACTS.md)
* ``export_cleaned_jobs()`` -> ``data/processed/cleaned_jobs.csv`` (entree du Module 2 - NLP)

Seules les annonces UNIQUES sont retournees : les doublons exacts (``duplicate_of`` renseigne) sont exclus.
Aucune donnee n'est inventee : si la base est vide, les fonctions retournent une liste / un fichier vides.
"""
import csv
from pathlib import Path

from src.data_engineering.database import Database
from src.data_engineering.monitor import DB_FILE, ROOT

PROCESSED_FILE = ROOT / "data" / "processed" / "cleaned_jobs.csv"

# Colonnes du contrat 4.1 (docs/integration_guide.md) - dans cet ordre
CLEANED_COLUMNS = ("job_id", "source", "source_url", "title", "description", "location", "posted_date")

_SQL = (
    "SELECT job_id, source, url, title, description, location, city, posted_date "
    "FROM jobs WHERE duplicate_of IS NULL{extra} ORDER BY job_id"
)


def _to_contract(row):
    """Ligne SQLite -> dictionnaire du contrat. Toutes les valeurs sont des chaines (jamais None)."""
    return {
        "job_id": str(row["job_id"]),
        "source": row["source"] or "",
        "source_url": row["url"] or "",
        "title": row["title"] or "",
        "description": row["description"] or "",
        "location": row["location"] or row["city"] or "",
        "posted_date": row["posted_date"] or "",          # AAAA-MM-JJ, ou "" si inconnue
    }


def load_cleaned_jobs(db_path=None, only_it=False, active_only=False):
    """Annonces uniques de la base, au format du contrat ``cleaned_jobs``.

    only_it     : ne garder que les annonces marquees ``is_it`` (heuristique : a verifier, voir README).
    active_only : ne garder que les annonces encore presentes sur la source.
    """
    db_path = Path(db_path or DB_FILE)
    if not db_path.exists():
        raise FileNotFoundError(
            f"Base introuvable : {db_path}. Lancez d'abord une collecte "
            "(python -m src.data_engineering.monitor collect) ou un import (... monitor import <fichier>).")
    extra = (" AND is_it=1" if only_it else "") + (" AND is_active=1" if active_only else "")
    db = Database(db_path)
    try:
        return [_to_contract(r) for r in db.query(_SQL.format(extra=extra))]
    finally:
        db.close()


def get_job_data(only_it=False, active_only=False):
    """Contrat Membre 1 -> agents : liste de dicts avec au moins ``job_id``, ``title``, ``description`` (str)."""
    return load_cleaned_jobs(only_it=only_it, active_only=active_only)


def export_cleaned_jobs(path=PROCESSED_FILE, db_path=None, only_it=False, active_only=False):
    """Ecrit ``cleaned_jobs.csv`` (UTF-8, colonnes du contrat). Retourne le nombre de lignes ecrites.

    Fichier destine aux modules suivants (pandas) : UTF-8 sans BOM, valeurs non modifiees.
    Ne pas l'ouvrir dans Excel pour y enregistrer : utiliser ``monitor export`` pour un export bureautique.
    """
    rows = load_cleaned_jobs(db_path, only_it=only_it, active_only=active_only)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CLEANED_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)
