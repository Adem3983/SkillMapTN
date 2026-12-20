"""Tests de src/machine_learning/classifier.py et de son branchement dans src/agents/tools.py.

Aucun test ne depend du vrai best_model.joblib (ignore par Git) : un petit modele
est entraine sur des donnees synthetiques dans un dossier temporaire.
"""
import joblib
import pandas as pd
import pytest

from src.agents import tools
from src.agents.validation import ALLOWED_CATEGORIES, validate_job_categories
from src.machine_learning import classifier
from src.machine_learning.classifier import ModelNotFoundError, classify_jobs
from src.machine_learning.train import build_pipeline, make_text

SEEDS = {
    "Data & BI": "data analyst power bi sql tableau reporting",
    "Software Development": "developpeur java spring react api backend",
    "Cloud / DevOps / Cybersecurity": "devops docker kubernetes aws terraform pentest",
    "Embedded & IoT": "embarque microcontroleur arduino iot capteurs firmware",
    "Non-IT": "marketing community management reseaux sociaux contenu",
}


def _train_toy(model_name, path, n=12):
    df = pd.DataFrame([{"title": c.split()[0], "description": f"{t} variante {i}", "category": c}
                       for c, t in SEEDS.items() for i in range(n)])
    pipe = build_pipeline(model_name).fit(make_text(df), df["category"])
    joblib.dump({"pipeline": pipe, "meta": {"model": model_name}}, path)
    return path


@pytest.fixture
def model_path(tmp_path):
    classifier._load.cache_clear()
    return _train_toy("linear_svm", tmp_path / "toy.joblib")


def _job(job_id, title, description):
    return {"job_id": job_id, "title": title, "description": description}


def test_classify_jobs_output_contract(model_path):
    jobs = [_job("a", "Analyste", "data analyst power bi sql reporting"),
            _job(2, "Dev", "developpeur java spring backend api")]
    res = classify_jobs(jobs, model_path=model_path)

    assert [r["job_id"] for r in res] == ["a", "2"]          # ordre conserve, job_id en str
    assert all(r["category"] in ALLOWED_CATEGORIES for r in res)
    assert all(0.0 <= r["confidence"] <= 1.0 for r in res)
    assert validate_job_categories(res)


def test_classify_jobs_predicts_expected_categories(model_path):
    res = classify_jobs([_job("1", "Admin", "devops docker kubernetes terraform"),
                         _job("2", "Chargé", "marketing community management contenu")],
                        model_path=model_path)
    assert [r["category"] for r in res] == ["Cloud / DevOps / Cybersecurity", "Non-IT"]


def test_classify_jobs_probabilistic_model(tmp_path):
    classifier._load.cache_clear()
    path = _train_toy("logistic_regression", tmp_path / "lr.joblib")
    res = classify_jobs([_job("1", "Data", "data analyst power bi sql")], model_path=path)
    assert res[0]["category"] == "Data & BI" and 0.0 < res[0]["confidence"] <= 1.0


def test_classify_jobs_empty_list(model_path):
    assert classify_jobs([], model_path=model_path) == []


def test_classify_jobs_missing_model(tmp_path):
    classifier._load.cache_clear()
    with pytest.raises(ModelNotFoundError):
        classify_jobs([_job("1", "t", "d")], model_path=tmp_path / "absent.joblib")


@pytest.mark.parametrize("bad", [
    {"job_id": "1", "title": "t"},                              # champ manquant
    {"job_id": "1", "title": " ", "description": ""},          # texte vide
    {"job_id": " ", "title": "t", "description": "d"},         # job_id vide
])
def test_classify_jobs_rejects_invalid_jobs(model_path, bad):
    with pytest.raises(ValueError):
        classify_jobs([bad], model_path=model_path)


def test_tool_uses_real_classifier(monkeypatch):
    fake = [{"job_id": "001", "category": "Non-IT", "confidence": 0.9}]
    monkeypatch.setattr(tools, "ml_classify_jobs", lambda jobs: fake)
    assert tools.classify_jobs(tools.get_job_data()) == fake


def test_tool_falls_back_to_mock_without_model(monkeypatch, caplog):
    def _absent(jobs):
        raise ModelNotFoundError("absent")
    monkeypatch.setattr(tools, "ml_classify_jobs", _absent)
    monkeypatch.delenv("SKILLMAP_STRICT_ML", raising=False)
    with caplog.at_level("WARNING"):
        res = tools.classify_jobs(tools.get_job_data())
    assert validate_job_categories(res)
    assert "MOCK" in caplog.text


def test_tool_strict_mode_raises_without_model(monkeypatch):
    def _absent(jobs):
        raise ModelNotFoundError("absent")
    monkeypatch.setattr(tools, "ml_classify_jobs", _absent)
    monkeypatch.setenv("SKILLMAP_STRICT_ML", "1")
    with pytest.raises(ModelNotFoundError):
        tools.classify_jobs(tools.get_job_data())