"""Prediction : charge le modele entraine et classe des annonces (fonction du Membre 3).

Contrat (voir src/agents/validation.py::validate_job_categories) :
    classify_jobs([{"job_id", "title", "description"}, ...])
        -> [{"job_id": str, "category": str, "confidence": float}, ...]

`confidence` est un score RELATIF dans [0, 1] (probabilite pour la regression
logistique / Naive Bayes ; softmax des marges pour le SVM lineaire). Il n'est
pas calibre : il sert a comparer des annonces entre elles, pas a annoncer
une probabilite de succes.

Le modele est produit par `python -m src.machine_learning.train` (le fichier
.joblib est ignore par Git : chaque machine doit le regenerer).
"""
import logging
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from .config import MODEL_FILE
from .train import make_text

logger = logging.getLogger(__name__)
REQUIRED_FIELDS = ("job_id", "title", "description")


class ModelNotFoundError(FileNotFoundError):
    """Le modele entraine est introuvable : lancer `python -m src.machine_learning.train`."""


@lru_cache(maxsize=4)
def _load(path_str):
    path = Path(path_str)
    if not path.exists():
        raise ModelNotFoundError(
            f"Modele introuvable : {path}. Lancer : python -m src.machine_learning.train")
    bundle = joblib.load(path)
    trained_with = bundle.get("meta", {}).get("sklearn_version")
    if trained_with and trained_with != sklearn.__version__:
        logger.warning("Modele entraine avec scikit-learn %s, version actuelle %s : "
                       "reentrainer si les predictions semblent incoherentes.",
                       trained_with, sklearn.__version__)
    return bundle["pipeline"], bundle.get("meta", {})


def load_model(path=None):
    """Retourne (pipeline, meta). Le modele est charge une seule fois puis garde en memoire."""
    return _load(str(path or MODEL_FILE))


def _scores(pipe, X):
    """Matrice (n_annonces, n_classes) de scores dans [0, 1] dont chaque ligne somme a 1."""
    if hasattr(pipe, "predict_proba"):
        return pipe.predict_proba(X)
    s = np.asarray(pipe.decision_function(X), dtype=float)
    if s.ndim == 1:                              # cas binaire
        s = np.column_stack([-s, s])
    e = np.exp(s - s.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def _check(jobs):
    if not isinstance(jobs, list):
        raise TypeError("jobs doit etre une liste de dictionnaires.")
    for i, job in enumerate(jobs):
        if not isinstance(job, dict):
            raise TypeError(f"Annonce {i} : un dictionnaire est attendu.")
        for f in REQUIRED_FIELDS:
            if f not in job:
                raise ValueError(f"Annonce {i} : champ manquant '{f}'.")
        if not str(job["title"]).strip() and not str(job["description"]).strip():
            raise ValueError(f"Annonce {i} : titre et description vides, classification impossible.")
        if not str(job["job_id"]).strip():
            raise ValueError(f"Annonce {i} : job_id vide.")


def classify_jobs(jobs, model_path=None):
    """Classe chaque annonce ; l'ordre de la liste d'entree est conserve."""
    _check(jobs)
    if not jobs:
        return []
    pipe, _ = load_model(model_path)
    df = pd.DataFrame({"title": [str(j["title"]) for j in jobs],
                       "description": [str(j["description"]) for j in jobs]})
    scores = _scores(pipe, make_text(df))
    best = scores.argmax(axis=1)
    return [{"job_id": str(job["job_id"]),
             "category": str(pipe.classes_[k]),
             "confidence": round(float(scores[i, k]), 3)}
            for i, (job, k) in enumerate(zip(jobs, best))]