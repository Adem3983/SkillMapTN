"""
build_jobs_with_skills.py - produit le livrable du Member 2.

    python -m src.nlp.build_jobs_with_skills

Entree  : data/processed/cleaned_jobs.csv                (Member 1)
Sorties : data/processed/jobs_with_skills.csv            (contrat : 7 colonnes + skills + skill_evidence
                                                          + has_skills + is_it)
          data/processed/jobs_nlp_enriched.csv           (pour l'EDA : textes nettoyes, sections, langue,
                                                          entreprise, ligne de competences, termes non mappes)

`skills` et `skill_evidence` sont des chaines JSON (liste de noms canoniques / liste de preuves).
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd

from .preprocessing import preprocess_job
from .skill_extractor import extract_job_skills

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "data" / "processed" / "cleaned_jobs.csv"
DEFAULT_OUTPUT = ROOT / "data" / "processed" / "jobs_with_skills.csv"
DEFAULT_ENRICHED = ROOT / "data" / "processed" / "jobs_nlp_enriched.csv"
BASE_COLUMNS = ["job_id", "source", "source_url", "title", "description", "location", "posted_date"]


def _j(obj) -> str:
    return json.dumps(obj, ensure_ascii=False)


def build(input_csv=DEFAULT_INPUT, output_csv=DEFAULT_OUTPUT, enriched_csv=DEFAULT_ENRICHED):
    df = pd.read_csv(input_csv, dtype=str, keep_default_na=False)
    missing = [c for c in BASE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes dans {input_csv}: {missing}")

    rows, enriched = [], []
    for rec in df.to_dict("records"):
        pre = preprocess_job(rec["title"], rec["description"])
        res = extract_job_skills(rec["title"], rec["description"])
        base = {c: rec[c] for c in BASE_COLUMNS}
        rows.append({**base, "skills": _j(res["skills"]), "skill_evidence": _j(res["evidence"]),
                     "has_skills": res["has_skills"], "is_it": res["is_it"]})
        enriched.append({**base, **pre, "skills": _j(res["skills"]), "n_skills": len(res["skills"]),
                         "has_skills": res["has_skills"], "is_it": res["is_it"],
                         "unmapped_listed": _j(res["unmapped_listed"])})

    out = pd.DataFrame(rows)
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_csv, index=False, encoding="utf-8")            # UTF-8 sans BOM
    pd.DataFrame(enriched).to_csv(enriched_csv, index=False, encoding="utf-8")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(DEFAULT_INPUT))
    ap.add_argument("--output", default=str(DEFAULT_OUTPUT))
    ap.add_argument("--enriched", default=str(DEFAULT_ENRICHED))
    args = ap.parse_args()
    out = build(args.input, args.output, args.enriched)

    skills = out["skills"].apply(json.loads)
    cnt = Counter(s for lst in skills for s in lst)
    print(f"{len(out)} annonces -> {args.output}")
    print(f"avec competences : {int(out['has_skills'].sum())} / {len(out)}")
    print(f"is_it            : {int(out['is_it'].sum())} / {len(out)}")
    print(f"competences/annonce (moyenne) : {skills.apply(len).mean():.1f}")
    print("Top 25 competences :")
    for name, n in cnt.most_common(25):
        print(f"  {n:4d}  {name}")


if __name__ == "__main__":
    main()