"""Tests du module NLP (Member 2). Aucun reseau, aucune donnee privee : textes inspires de vraies annonces."""
import json

import pytest

from src.nlp.preprocessing import (detect_language, find_skills_lines, normalize_text, preprocess_job,
                                   split_sections)
from src.nlp.skill_extractor import extract_job_skills, extract_skills
from src.nlp.skill_normalizer import normalize_skill, normalize_skills

BI = (
    "Le sujet : Sastra Energy propose un stage PFE à Tunis. Le stagiaire contribue à une plateforme "
    "décisionnelle : Data Warehouse, ETL/ELT avec Airflow et dbt, tableaux de bord Power BI.\n"
    "Missions : Automatiser les pipelines ETL/ELT et intégrer MongoDB, des API et Excel .\n"
    "Profil recherché : Niveau : Fin de cycle ingénieur . Compétences et outils : Python, Airflow, dbt, "
    "PostgreSQL, Power BI, Scikit-learn, XGBoost"
)


# ------------------------------------------------------------------ preprocessing
def test_normalize_text_apostrophes_et_espaces():
    assert normalize_text("L’IA   d\u2019aujourd’hui\u00a0!") == "L'IA d'aujourd'hui !"
    assert normalize_text(None) == ""
    assert normalize_text(float("nan")) == ""


def test_sections_et_ligne_de_competences():
    norm = normalize_text(BI)
    names = [n for n, _, _ in split_sections(norm)]
    assert names == ["sujet", "missions", "profil"]
    (s, e), = find_skills_lines(norm)
    assert norm[s:e].startswith("Python, Airflow") and norm[s:e].endswith("XGBoost")


def test_ligne_de_competences_s_arrete_au_separateur_point():
    norm = normalize_text("Profil recherché : Stack : React, TypeScript . Un plus : Figma")
    (s, e), = find_skills_lines(norm)
    assert norm[s:e] == "React, TypeScript"


def test_langue():
    assert detect_language("Le stagiaire contribue à une plateforme pour les équipes de la banque") == "fr"
    assert detect_language("The intern will build the platform and deploy it for our customers") == "en"
    assert detect_language("PFE") == "inconnu"


def test_preprocess_job_champs():
    p = preprocess_job("Titre", BI)
    assert p["has_skills_line"] and p["company"] == "Sastra Energy" and "\n" not in p["description_clean"]


# ------------------------------------------------------------------ extraction
def test_extraction_liste_et_texte_avec_preuves():
    r = extract_job_skills("Plateforme BI", BI)
    for s in ["Python", "Airflow", "dbt", "PostgreSQL", "Power BI", "scikit-learn", "XGBoost", "MongoDB", "Excel",
              "ETL/ELT", "Data Warehouse"]:
        assert s in r["skills"], s
    assert len(r["skills"]) == len(set(r["skills"]))
    ev = {e["skill"]: e for e in r["evidence"]}
    assert ev["Python"]["source"] == "liste" and ev["Python"]["matched"] == "Python"
    assert ev["MongoDB"]["source"] == "texte" and ev["MongoDB"]["section"] == "missions"
    assert all({"skill", "category", "matched", "source", "section", "context"} <= set(e) for e in r["evidence"])
    assert r["has_skills"] and r["is_it"]
    json.dumps(r["evidence"], ensure_ascii=False)       # serialisable


def test_c_cpp_csharp_distincts():
    r = extract_job_skills("", "Profil recherché : Compétences et outils : C, C++, C#, Python")
    assert {"C", "C++", "C#"} <= set(r["skills"])
    r = extract_job_skills("", "Missions : écrire du code en C++ pour le firmware")
    assert "C++" in r["skills"] and "C" not in r["skills"] and "C#" not in r["skills"]
    r = extract_job_skills("", "Profil recherché : Environnement technique proposé : ESP32, C / C++, KiCad")
    assert {"C", "C++"} <= set(r["skills"])


def test_sigles_ambigus_seulement_dans_une_liste():
    r = extract_job_skills("", "Missions : R&D sur la fiscalité. Le Go est un jeu.")
    assert "R" not in r["skills"] and "Go" not in r["skills"]
    r = extract_job_skills("", "Profil recherché : Compétences requises : R, Go, SQL")
    assert {"R", "Go", "SQL"} <= set(r["skills"])


def test_iam_du_cabinet_ignore_dans_le_sujet():
    sujet = "Le sujet : Security Accent, cabinet spécialisé en gestion des identités et des accès (IAM), propose un PFE. "
    r = extract_job_skills("", sujet + "Missions : Développer un tableau de bord . Profil recherché : Python")
    assert "IAM" not in r["skills"]
    r = extract_job_skills("", sujet + "Missions : Configurer la solution IAM . Profil recherché : Python")
    assert "IAM" in r["skills"]


def test_competence_plus_courte_contenue_ecartee():
    r = extract_job_skills("", "Missions : migrer la base SQL Server")
    assert "SQL Server" in r["skills"] and "SQL" not in r["skills"]


def test_langgraph_et_langchain_separes():
    assert extract_job_skills("", "Missions : agents avec LangGraph")["skills"] == ["LangGraph"]
    r = extract_job_skills("", "Profil recherché : Stack : LangGraph / LangChain, FastAPI")
    assert {"LangGraph", "LangChain", "FastAPI"} <= set(r["skills"])


def test_accents_et_variantes():
    r = extract_job_skills("", "Missions : séries temporelles et analyse prédictive avec PowerBI et scikit learn")
    assert {"Time Series", "Power BI", "scikit-learn"} <= set(r["skills"])


def test_annonce_non_it_sans_competence_technique():
    r = extract_job_skills("Fiscalité internationale", "Le sujet : Deloitte propose un PFE Tax & Legal. "
                           "Missions : Analyser les enjeux fiscaux des opérations transfrontalières .")
    assert r["skills"] == [] and not r["has_skills"] and not r["is_it"]
    r = extract_job_skills("Audit", "Missions : Analyser la norme IFRS 15 . Profil recherché : Master en comptabilité")
    assert "IFRS" in r["skills"] and not r["is_it"]          # une norme n'est pas une competence IT


def test_termes_listes_non_mappes_signales():
    r = extract_job_skills("", "Profil recherché : Compétences et outils : Python, Zork9")
    assert r["unmapped_listed"] == ["Zork9"]


def test_texte_vide():
    r = extract_job_skills("", "")
    assert r["skills"] == [] and r["evidence"] == []


def test_titre_utilise_en_dernier_recours():
    r = extract_job_skills("Application Flutter", "Missions : Concevoir les interfaces")
    assert r["skills"] == ["Flutter"] and r["evidence"][0]["source"] == "titre"


def test_compatibilite_avec_l_ancien_extracteur():
    assert "Python" in extract_skills("Compétences : Python, Docker")
    ev = extract_skills("Missions : utiliser Docker", with_evidence=True)
    assert ev and set(ev[0]) == {"skill", "category", "matched"}
    assert extract_skills("") == []


# ------------------------------------------------------------------ normalisation
@pytest.mark.parametrize("raw,expected", [
    ("postgres", "PostgreSQL"), ("PowerBI", "Power BI"), ("scikit learn", "scikit-learn"),
    ("NODEJS", "Node.js"), ("k8s", "Kubernetes"), ("r", "R"), ("c++", "C++"), ("Zork9", None), ("", None),
])
def test_normalize_skill(raw, expected):
    assert normalize_skill(raw) == expected


def test_normalize_skills_dedoublonne():
    assert normalize_skills(["postgres", "PostgreSQL", "inconnu", "Docker"]) == ["PostgreSQL", "Docker"]
    assert normalize_skills(["inconnu"], keep_unknown=True) == ["inconnu"]