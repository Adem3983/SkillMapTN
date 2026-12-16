"""Tests du module d'analyse (Membre 4) : marché et skill gap. Aucun accès réseau."""
import pytest

from src.agents.validation import validate_market_analysis, validate_skill_gap
from src.analysis import (
    analyze_market,
    calculate_skill_gap,
    calculer_skill_gap,
    charger_offres_csv,
    demande_competences,
    formater_recommandations,
    frequences_competences,
    offres_depuis_jobs,
)
from src.analysis.normalisation import lire_competences, nom_canonique

DATA_BI = [
    ["Python", "SQL", "Power BI"],
    ["SQL", "Machine Learning", "Python"],
    ["SQL", "Power BI", "Excel"],
    ["Python", "Machine Learning", "Pandas"],
    ["SQL", "Power BI", "Tableau"],
    ["Python", "SQL", "Machine Learning"],
    ["SQL", "Excel", "Power BI"],
    ["Python", "Deep Learning", "Machine Learning"],
    ["SQL", "Power BI", "Python"],
    ["Pandas", "SQL", "Tableau"],
]


@pytest.fixture
def offres():
    """Les 10 annonces Data & BI du prototype + 2 annonces d'une autre catégorie."""
    data = [{"category": "Data & BI", "skills": s} for s in DATA_BI]
    data.append({"category": "Software Development", "skills": ["Java", "Spring"]})
    data.append({"category": "Software Development", "skills": ["JavaScript", "React"]})
    return data


PROFIL = {"target_category": "Data & BI", "declared_skills": ["Python", "SQL", "Pandas"]}


# --------------------------------------------------------------------------- normalisation
def test_nom_canonique_ignore_la_casse():
    assert nom_canonique("Pandas") == nom_canonique("pandas")


def test_nom_canonique_reconnait_les_alias():
    assert nom_canonique("ML") == "Machine Learning"


def test_nom_canonique_garde_une_competence_inconnue():
    assert nom_canonique("  Logiciel   Maison ") == "Logiciel Maison"


@pytest.mark.parametrize("valeur, attendu", [
    (["Python", "python", " SQL "], ["Python", "SQL"]),
    ("Python; SQL", ["Python", "SQL"]),
    ("Python, SQL|Excel", ["Python", "SQL", "Excel"]),
    ("['Python', 'SQL']", ["Python", "SQL"]),
    ("[Python, SQL]", ["Python", "SQL"]),
    ("", []),
    (None, []),
    (float("nan"), []),
])
def test_lire_competences(valeur, attendu):
    assert lire_competences(valeur) == attendu


# --------------------------------------------------------------------------- marché
def test_demande_reprend_l_exemple_de_la_methodologie(offres):
    demande = {l["skill"]: (l["annonces"], l["total"]) for l in demande_competences(offres, "Data & BI")}
    assert demande["Power BI"] == (5, 10)
    assert demande["Machine Learning"] == (4, 10)
    assert demande["SQL"] == (8, 10)


def test_une_annonce_compte_une_seule_fois_par_competence():
    offres = [{"category": "Data & BI", "skills": ["Python", "python", "Python"]}]
    assert frequences_competences(offres) == {"Python": 1}


def test_les_annonces_sans_competence_restent_dans_le_total():
    offres = [
        {"category": "Data & BI", "skills": ["SQL"]},
        {"category": "Data & BI", "skills": []},
    ]
    ligne = demande_competences(offres)[0]
    assert (ligne["annonces"], ligne["total"], ligne["market_demand"]) == (1, 2, 0.5)


def test_sans_categorie_on_analyse_tout_le_marche(offres):
    assert demande_competences(offres)[0]["total"] == 12


def test_analyze_market_respecte_le_contrat():
    analyse = analyze_market({"Python": 25, "SQL": 20, "Machine Learning": 15}, top_n=2)
    assert analyse == {"most_demanded_skills": ["Python", "SQL"], "total_jobs": 25}
    assert validate_market_analysis(analyse)


def test_analyze_market_utilise_total_jobs_s_il_est_fourni():
    assert analyze_market({"Python": 2}, total_jobs=40)["total_jobs"] == 40


def test_analyze_market_sans_donnees():
    analyse = analyze_market({})
    assert analyse == {"most_demanded_skills": [], "total_jobs": 0}
    assert validate_market_analysis(analyse)


# --------------------------------------------------------------------------- skill gap
def test_skill_gap_reprend_le_tableau_de_la_methodologie(offres):
    resultat = calculer_skill_gap(PROFIL, offres)
    attendu = [("Power BI", 5), ("Machine Learning", 4), ("Excel", 2), ("Tableau", 2), ("Deep Learning", 1)]
    assert [(l["skill"], l["annonces"]) for l in resultat["missing"]] == attendu
    assert [l["priority"] for l in resultat["missing"]] == [1, 2, 3, 4, 5]
    assert all(l["total"] == 10 and l["gap_status"] == "missing" for l in resultat["missing"])


def test_pandas_declare_n_est_pas_manquant(offres):
    """Le bug du prototype : « Pandas » (profil) contre « pandas » (taxonomie)."""
    resultat = calculer_skill_gap(PROFIL, offres)
    manquantes = [l["skill"] for l in resultat["missing"]]
    presentes = [l["skill"] for l in resultat["present"]]
    assert "pandas" not in manquantes
    assert "pandas" in presentes


def test_alias_declare_est_reconnu(offres):
    profil = {"target_category": "Data & BI", "declared_skills": ["ML"]}
    manquantes = [l["skill"] for l in calculer_skill_gap(profil, offres)["missing"]]
    assert "Machine Learning" not in manquantes


def test_anciennes_cles_du_prototype_acceptees(offres):
    profil = {"metier_cible": "Data & BI", "competences": ["Python", "SQL", "Pandas"]}
    assert calculer_skill_gap(profil, offres) == calculer_skill_gap(PROFIL, offres)


def test_categorie_sans_annonce_donnees_insuffisantes(offres):
    resultat = calculer_skill_gap(PROFIL, offres, categorie="Cloud / DevOps / Cybersecurity")
    assert resultat["status"] == "insufficient_data"
    assert resultat["message"] == "Données insuffisantes"
    assert resultat["missing"] == []


def test_aucune_maitrise_inferee(offres):
    """Un étudiant sans compétence déclarée : tout ce que demande le marché est manquant."""
    resultat = calculer_skill_gap({"target_category": "Data & BI", "declared_skills": []}, offres)
    assert resultat["present"] == []
    assert len(resultat["missing"]) == 8


def test_competence_declaree_absente_des_annonces_est_signalee(offres):
    profil = {"target_category": "Data & BI", "declared_skills": ["Python", "Cobol"]}
    assert calculer_skill_gap(profil, offres)["declared_not_in_offers"] == ["Cobol"]


def test_formater_recommandations_affiche_numerateur_et_denominateur(offres):
    phrases = formater_recommandations(calculer_skill_gap(PROFIL, offres), n=2)
    assert phrases == [
        "1. Power BI : 5/10 annonces (50 %)",
        "2. Machine Learning : 4/10 annonces (40 %)",
    ]


def test_formater_recommandations_donnees_insuffisantes(offres):
    resultat = calculer_skill_gap(PROFIL, offres, categorie="Systems & Networks")
    assert formater_recommandations(resultat) == ["Données insuffisantes"]


def test_calculate_skill_gap_respecte_le_contrat():
    gap = calculate_skill_gap(["Python", "pandas"], ["Python", "SQL", "Pandas", "Power BI"])
    assert gap == {"missing_skills": ["SQL", "Power BI"], "matched_skills": ["Python", "pandas"]}
    assert validate_skill_gap(gap)


def test_calculate_skill_gap_listes_vides():
    gap = calculate_skill_gap([], [])
    assert gap == {"missing_skills": [], "matched_skills": []}
    assert validate_skill_gap(gap)


# --------------------------------------------------------------------------- chargement
def test_charger_offres_csv(tmp_path):
    fichier = tmp_path / "jobs_with_skills.csv"
    fichier.write_text(
        "job_id,title,predicted_category,skills\n"
        "001,Data Analyst,Data & BI,\"['Python', 'SQL']\"\n"
        "002,Dev Java,Software Development,Java; Spring\n"
        "003,Sans competence,Data & BI,\n",
        encoding="utf-8",
    )
    offres = charger_offres_csv(fichier)
    assert [o["skills"] for o in offres] == [["Python", "SQL"], ["Java", "Spring"], []]
    assert offres[0]["category"] == "Data & BI"


def test_offres_depuis_jobs_utilise_l_extracteur_nlp():
    jobs = [{"job_id": "001", "title": "Data Analyst", "description": "Maîtrise de Python, SQL et Power BI."}]
    categories = [{"job_id": "001", "category": "Data & BI"}]
    offres = offres_depuis_jobs(jobs, categories)
    assert {"Python", "SQL", "Power BI"} <= set(offres[0]["skills"])
    assert offres[0]["category"] == "Data & BI"
