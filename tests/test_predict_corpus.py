"""Tests de src/machine_learning/predict_corpus.py (modele synthetique, aucun .joblib requis)."""
import joblib
import pandas as pd

from src.agents.validation import ALLOWED_CATEGORIES
from src.machine_learning import classifier
from src.machine_learning.predict_corpus import classify_file
from src.machine_learning.train import build_pipeline, make_text

SEEDS = {
    "Data & BI": "data analyst power bi sql tableau reporting",
    "Software Development": "developpeur java spring react api backend",
    "Non-IT": "marketing community management reseaux sociaux contenu",
}


def _setup(tmp_path):
    classifier._load.cache_clear()
    tr = pd.DataFrame([{"title": c.split()[0], "description": f"{t} variante {i}", "category": c}
                       for c, t in SEEDS.items() for i in range(12)])
    model = tmp_path / "m.joblib"
    joblib.dump({"pipeline": build_pipeline("linear_svm").fit(make_text(tr), tr["category"]), "meta": {}}, model)
    jobs = pd.DataFrame({"job_id": ["1", "2", "3", "4", "4"],
                         "title": ["Analyste", "Dev", "Chargé", "", "doublon"],
                         "description": ["power bi sql reporting data", "java spring backend api",
                                         "marketing contenu community", "", "x"]})
    jobs.to_csv(tmp_path / "jobs.csv", index=False)
    pd.DataFrame({"job_id": ["1"], "title": ["Analyste"], "description": ["power bi sql reporting data"],
                  "category": ["Data & BI"]}).to_csv(tmp_path / "labels.csv", index=False)
    return model


def _run(tmp_path, model):
    return classify_file(tmp_path / "jobs.csv", tmp_path / "out.csv", tmp_path / "queue.csv",
                         tmp_path / "labels.csv", model_path=model)


def test_classified_file_columns_and_categories(tmp_path):
    df, skipped = _run(tmp_path, _setup(tmp_path))
    out = pd.read_csv(tmp_path / "out.csv", dtype=str, encoding="utf-8-sig")

    assert len(out) == 4 and skipped == 1                         # doublon retire, texte vide ignore
    assert {"predicted_category", "confidence", "validated_category"} <= set(out.columns)
    assert set(out["predicted_category"].dropna()) <= ALLOWED_CATEGORIES
    assert out.loc[out.job_id == "4", "predicted_category"].isna().all()   # pas de prediction inventee


def test_validated_category_comes_from_labels(tmp_path):
    _run(tmp_path, _setup(tmp_path))
    out = pd.read_csv(tmp_path / "out.csv", dtype=str, encoding="utf-8-sig")
    assert out.set_index("job_id").loc["1", "validated_category"] == "Data & BI"
    assert out["validated_category"].isna().sum() == 3


def test_annotation_queue_is_blind_and_excludes_labeled(tmp_path):
    _run(tmp_path, _setup(tmp_path))
    q = pd.read_csv(tmp_path / "queue.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")
    assert list(q.columns) == ["job_id", "title", "description", "category"]   # format labels.csv
    assert set(q["job_id"]) == {"2", "3"}                          # ni deja etiquetee, ni texte vide
    assert (q["category"] == "").all()                             # aucune prediction visible