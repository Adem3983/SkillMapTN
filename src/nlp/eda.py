"""
eda.py - Etape 3 : analyse exploratoire du dataset (Member 2).

    python -m src.nlp.eda

Ecrit dans data/processed/nlp_eda/ :
  eda_summary.txt       chiffres cles (longueurs, villes, entreprises, langues, couverture)
  eda_overview.png      4 graphiques
  top_listed_terms.csv  items les plus frequents des lignes "Competences et outils"
  unmapped_terms.csv    items listes MAIS absents de la taxonomie -> a ajouter dans skills_taxonomy.json
  top_words.csv         mots les plus frequents dans les textes
  skill_frequency.csv   frequence de chaque competence extraite (nb d'annonces)
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pandas as pd

from .preprocessing import preprocess_job, top_words
from .skill_extractor import extract_job_skills

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "data" / "processed" / "cleaned_jobs.csv"
OUT_DIR = ROOT / "data" / "processed" / "nlp_eda"


def run_eda(input_csv=INPUT, out_dir=OUT_DIR):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(input_csv, dtype=str, keep_default_na=False)

    pre = pd.DataFrame([preprocess_job(r["title"], r["description"]) for r in df.to_dict("records")])
    res = [extract_job_skills(r["title"], r["description"]) for r in df.to_dict("records")]
    df = pd.concat([df, pre], axis=1)
    df["n_skills"] = [len(r["skills"]) for r in res]
    df["is_it"] = [r["is_it"] for r in res]

    L = []
    L.append(f"Annonces : {len(df)}")
    L.append(f"Descriptions manquantes : {(df['description'].str.strip() == '').sum()}")
    L.append("\n== Longueur des descriptions (mots) ==")
    L.append(df["n_words"].describe().round(1).to_string())
    L.append("\n== Villes ==")
    L.append(df["location"].value_counts().to_string())
    L.append("\n== Entreprises (extraites du texte) ==")
    L.append(df["company"].replace("", "(inconnue)").value_counts().to_string())
    L.append("\n== Langue des descriptions ==")
    L.append(df["language"].value_counts().to_string())
    L.append("\n== Langue des titres ==")
    L.append(df["title_language"].value_counts().to_string())
    L.append(f"\nAvec ligne 'Competences et outils' : {int(df['has_skills_line'].sum())} / {len(df)}")
    L.append(f"Au moins 1 competence extraite     : {int((df['n_skills'] > 0).sum())} / {len(df)}")
    L.append(f"Annonces is_it (heuristique)       : {int(df['is_it'].sum())} / {len(df)}")
    L.append("\n== Nombre de competences par annonce ==")
    L.append(df["n_skills"].describe().round(1).to_string())
    (out_dir / "eda_summary.txt").write_text("\n".join(L), encoding="utf-8")

    # termes listes (donnees reelles) et termes non mappes
    listed, unmapped = Counter(), Counter()
    for r in res:
        for t in r["unmapped_listed"]:
            unmapped[t] += 1
    for line in df["skills_line"]:
        for part in line.replace("|", ",").replace(";", ",").split(","):
            p = part.strip(" .")
            if 1 < len(p) <= 45:
                listed[p] += 1
    pd.DataFrame(listed.most_common(), columns=["terme", "annonces"]).to_csv(out_dir / "top_listed_terms.csv", index=False)
    pd.DataFrame(unmapped.most_common(), columns=["terme_non_mappe", "annonces"]).to_csv(out_dir / "unmapped_terms.csv", index=False)
    pd.DataFrame(top_words(df["description_clean"], 150), columns=["mot", "occurrences"]).to_csv(out_dir / "top_words.csv", index=False)
    freq = Counter(s for r in res for s in r["skills"])
    pd.DataFrame(freq.most_common(), columns=["competence", "annonces"]).to_csv(out_dir / "skill_frequency.csv", index=False)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 2, figsize=(13, 9))
        df["n_words"].plot.hist(bins=20, ax=ax[0][0], title="Longueur des descriptions (mots)")
        df["location"].value_counts().head(8).plot.barh(ax=ax[0][1], title="Villes").invert_yaxis()
        df["company"].replace("", "(inconnue)").value_counts().head(12).plot.barh(ax=ax[1][0], title="Entreprises").invert_yaxis()
        pd.Series(dict(freq.most_common(15))).plot.barh(ax=ax[1][1], title="Top 15 competences").invert_yaxis()
        plt.tight_layout()
        fig.savefig(out_dir / "eda_overview.png", dpi=110)
    except Exception as exc:  # matplotlib facultatif
        print("Graphiques ignores :", exc)

    print("\n".join(L))
    print(f"\nRapports ecrits dans {out_dir}")
    print("A faire : ouvrir unmapped_terms.csv et ajouter les termes pertinents dans skills_taxonomy.json")


if __name__ == "__main__":
    run_eda()