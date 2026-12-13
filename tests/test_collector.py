"""Tests de l'interface Module 1 -> reste du projet. Annonces FICTIVES, aucun reseau."""
import csv
import sqlite3
import tempfile
from pathlib import Path

import pytest

from src.agents.validation import validate_jobs
from src.data_engineering.collector import CLEANED_COLUMNS, export_cleaned_jobs, get_job_data, load_cleaned_jobs
from src.data_engineering.database import Database

DESC = "Annonce FICTIVE de test : développement d'une application web en Python avec une base SQL et des tests."


def _insert(db, key, title, company="Société Fictive", desc=DESC, city="Tunis", is_it=1, dup=None, active=1):
    ad = {"url": f"https://exemple.test/{key}", "title": title, "company": company, "description": desc,
          "city": city, "country": "TN", "location": f"{city}, Tunisie", "posted_date": "2026-11-01",
          "date_precision": "exact", "offer_type": "stage", "job_types": "", "stage_location": ""}
    with db.con:
        db.upsert("test", key, ad, raw_id=None)
        db.con.execute("UPDATE jobs SET is_it=?, duplicate_of=?, is_active=? WHERE source_key=?",
                       (is_it, dup, active, key))


@pytest.fixture()
def db_path(tmp_path):
    path = tmp_path / "t.db"
    db = Database(path)
    _insert(db, "a", "Développeur Python")
    _insert(db, "b", "Comptable", desc=DESC + " Comptabilité générale.", is_it=0)
    _insert(db, "c", "Ancienne offre", desc=DESC + " Autre.", active=0)
    _insert(db, "d", "Développeur Python (copie)", dup=1)
    db.close()
    return path


def test_contract_fields_and_types(db_path):
    jobs = load_cleaned_jobs(db_path)
    assert [j["title"] for j in jobs] == ["Développeur Python", "Comptable", "Ancienne offre"]   # copie exclue
    assert all(set(j) == set(CLEANED_COLUMNS) for j in jobs)
    assert all(isinstance(v, str) for j in jobs for v in j.values())


def test_output_accepted_by_agent_validation(db_path):
    assert validate_jobs(load_cleaned_jobs(db_path)) is True


def test_filters(db_path):
    assert [j["title"] for j in load_cleaned_jobs(db_path, only_it=True)] == ["Développeur Python", "Ancienne offre"]
    assert "Ancienne offre" not in [j["title"] for j in load_cleaned_jobs(db_path, active_only=True)]


def test_missing_database_is_an_explicit_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Base introuvable"):
        load_cleaned_jobs(tmp_path / "absente.db")
    assert not (tmp_path / "absente.db").exists()          # ne cree pas une base vide par erreur


def test_empty_database_gives_empty_list(tmp_path):
    Database(tmp_path / "v.db").close()
    assert load_cleaned_jobs(tmp_path / "v.db") == []


def test_export_csv_utf8_without_bom_and_roundtrip(db_path, tmp_path):
    out = tmp_path / "processed" / "cleaned_jobs.csv"
    assert export_cleaned_jobs(out, db_path=db_path) == 3
    assert not out.read_bytes().startswith(b"\xef\xbb\xbf")
    with open(out, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0]) == list(CLEANED_COLUMNS)
    assert rows[0]["title"] == "Développeur Python" and rows[0]["description"] == DESC


def test_get_job_data_reads_default_db(monkeypatch, db_path):
    import src.data_engineering.collector as collector
    monkeypatch.setattr(collector, "DB_FILE", db_path)
    assert len(get_job_data()) == 3
