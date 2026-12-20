"""Configuration commune du module ML (M3)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ANNOTATED_DIR = ROOT / "data" / "annotated"
LABELS_FILE = ANNOTATED_DIR / "labels.csv"
REPORT_DIR = ROOT / "data" / "processed" / "ml_reports"
MODEL_DIR = ROOT / "src" / "machine_learning" / "artifacts"
MODEL_FILE = MODEL_DIR / "best_model.joblib"
SEED = 42

# Doit rester identique a ALLOWED_CATEGORIES de src/agents/validation.py
CATEGORIES = [
    "Data & BI",
    "Software Development",
    "Systems & Networks",
    "Cloud / DevOps / Cybersecurity",
    "Embedded & IoT",
    "Non-IT",
]
NON_IT = "Non-IT"
IT_CATEGORIES = [c for c in CATEGORIES if c != NON_IT]

# Tolerance de saisie dans labels.csv (casse, francais, anciennes etiquettes)
LABEL_ALIASES = {
    "data & bi": "Data & BI", "data": "Data & BI",
    "software development": "Software Development",
    "developpement logiciel": "Software Development",
    "développement logiciel": "Software Development",
    "systems & networks": "Systems & Networks",
    "systemes & reseaux": "Systems & Networks",
    "systèmes & réseaux": "Systems & Networks",
    "cloud / devops / cybersecurity": "Cloud / DevOps / Cybersecurity",
    "cloud / devops / cybersécurité": "Cloud / DevOps / Cybersecurity",
    "devops": "Cloud / DevOps / Cybersecurity",
    "embedded & iot": "Embedded & IoT", "embedded": "Embedded & IoT",
    "embarque": "Embedded & IoT", "embarqué": "Embedded & IoT", "iot": "Embedded & IoT",
    "non-it": "Non-IT", "non it": "Non-IT", "hors it": "Non-IT", "hors-it": "Non-IT",
    "autre": "Non-IT",
}

CLEANED_JOBS = ROOT / "data" / "processed" / "cleaned_jobs.csv"

def normalize_label(value):
    """Etiquette canonique, ou None si vide / inconnue."""
    if value is None:
        return None
    v = str(value).strip()
    if not v:
        return None
    if v in CATEGORIES:
        return v
    return LABEL_ALIASES.get(v.lower())