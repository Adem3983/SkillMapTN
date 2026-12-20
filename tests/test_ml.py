"""Tests du module ML. Donnees synthetiques de test uniquement (jamais utilisees dans le corpus)."""
import pandas as pd
import pytest

from src.machine_learning.config import CATEGORIES, normalize_label
from src.machine_learning.evaluate import bootstrap_ci
from src.machine_learning.train import MODEL_NAMES, build_pipeline, compare_models, load_labeled, make_text

SEEDS = {
    "Data & BI": "data analyst power bi sql tableau reporting",
    "Software Development": "developpeur java spring react api backend",
    "Systems & Networks": "administrateur systemes reseaux cisco vlan linux",
    "Cloud / DevOps / Cybersecurity": "devops docker kubernetes aws terraform pentest",
    "Embedded & IoT": "embarque microcontroleur arduino iot capteurs firmware",
    "Non-IT": "marketing community management reseaux sociaux contenu",
}


def _toy(n=12):
    return pd.DataFrame([{"job_id": f"{c[:3]}{i}", "title": c.split()[0],
                          "description": f"{t} variante {i}", "category": c}
                         for c, t in SEEDS.items() for i in range(n)])


def test_normalize_label():
    assert normalize_label(" data & bi ") == "Data & BI"
    assert normalize_label("Hors IT") == "Non-IT"
    assert normalize_label("embarqué") == "Embedded & IoT"
    assert normalize_label("") is None and normalize_label("n'importe quoi") is None


def test_pipeline_predicts_only_known_categories():
    df = _toy()
    pipe = build_pipeline("logistic_regression").fit(make_text(df), df["category"])
    assert set(pipe.predict(make_text(df))) <= set(CATEGORIES)


def test_compare_models_three_rows():
    df = _toy()
    res = compare_models(make_text(df), df["category"], n_splits=3)
    assert set(res["model"]) == set(MODEL_NAMES)
    assert res["cv_macro_f1_mean"].between(0, 1).all()


def test_load_labeled_ignores_invalid_and_empty(tmp_path):
    f = tmp_path / "labels.csv"
    pd.DataFrame({"job_id": ["1", "2", "3"], "title": ["a", "b", "c"], "description": ["x", "y", "z"],
                  "category": ["Data & BI", "", "nimporte"]}).to_csv(f, index=False)
    assert list(load_labeled(f)["job_id"]) == ["1"]


def test_load_labeled_missing_column(tmp_path):
    f = tmp_path / "labels.csv"
    pd.DataFrame({"job_id": ["1"], "title": ["a"]}).to_csv(f, index=False)
    with pytest.raises(ValueError):
        load_labeled(f)


def test_bootstrap_ci_is_ordered():
    lo, hi = bootstrap_ci(["a", "b"] * 20, ["a", "b", "b", "b"] * 10, ["a", "b"], n=100)
    assert 0 <= lo <= hi <= 1