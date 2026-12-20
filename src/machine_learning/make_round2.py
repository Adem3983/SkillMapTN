"""Deuxieme tour d'annotation, cible (python -m src.machine_learning.make_round2).

A lancer apres `predict_corpus`. Choisit des annonces NON etiquetees (ni train, ni test) qui
aideront le plus le modele, pour l'ENTRAINEMENT uniquement (le jeu de test ne bouge pas, ce qui
permet de comparer avant / apres sur les memes 100 annonces) :
  - annonces predites "Systems & Networks" ou contenant des mots du reseau (classe tres rare)
  - annonces de "Cloud / DevOps" peu sures (souvent confondues avec Systems & Networks)
  - annonces Software / Data & BI peu sures (la frontiere la plus floue)
  - annonces Non-IT peu sures, et un peu de hasard
Ecrit dans data/annotated/ : annotation_round2.csv (a annoter, sans prediction) et
batch_plan_round2.csv (job_id, batch=train, group). Rien n'est ecrase.
"""
import argparse

import pandas as pd

from .config import ANNOTATED_DIR, ROOT, SEED
from .make_batches import MIN_TEXT, keyword_hits

CLASSIFIED = ROOT / "data" / "processed" / "classified_jobs.csv"
OUT_ANN = ANNOTATED_DIR / "annotation_round2.csv"
OUT_PLAN = ANNOTATED_DIR / "batch_plan_round2.csv"
SD, DB, CLOUD, NONIT = "Systems & Networks", "Data & BI", "Cloud / DevOps / Cybersecurity", "Non-IT"
SW = "Software Development"


def pick_round2(df, n=150, seed=SEED):
    pool = df[df["validated_category"].isna() & df["predicted_category"].notna()].copy()
    pool = pool[pool["description"].str.len() >= MIN_TEXT].drop_duplicates("job_id")
    if len(pool) < n:
        raise ValueError(f"Seulement {len(pool)} annonces disponibles pour {n} demandees.")
    pool["confidence"] = pool["confidence"].astype(float)
    pool = pool.sample(frac=1, random_state=seed)                     # departage les egalites au hasard
    pool["hits"] = keyword_hits(pool)

    parts = []

    def take(mask, k, group, sort_by=None, ascending=True):
        nonlocal pool
        sub = pool[mask(pool)]
        if sort_by:
            sub = sub.sort_values(sort_by, ascending=ascending, kind="stable")
        chosen = sub.head(k).assign(group=group)
        parts.append(chosen)
        pool = pool.drop(chosen.index)

    take(lambda d: d["predicted_category"] == SD, int(n * 0.18), "predit_reseaux")
    take(lambda d: d["hits"] >= 2, int(n * 0.27), "mots_cles_reseaux", "hits", False)
    take(lambda d: d["predicted_category"] == CLOUD, int(n * 0.12), "cloud_incertain", "confidence")
    take(lambda d: d["predicted_category"].isin([SW, DB]), int(n * 0.25), "frontiere_software_data", "confidence")
    take(lambda d: d["predicted_category"] == NONIT, int(n * 0.10), "nonit_incertain", "confidence")
    take(lambda d: d["confidence"] == d["confidence"], n - sum(len(p) for p in parts), "hasard")
    return pd.concat(parts)[["job_id", "title", "description", "group"]]


def write_round2(chosen, out_ann=OUT_ANN, out_plan=OUT_PLAN, seed=SEED):
    if out_ann.exists() or out_plan.exists():
        raise FileExistsError(f"{out_ann.name} ou {out_plan.name} existe deja : rien n'est ecrase.")
    shuffled = chosen.sample(frac=1, random_state=seed)               # l'ordre ne revele pas le groupe
    out_ann.parent.mkdir(parents=True, exist_ok=True)
    shuffled[["job_id", "title", "description"]].assign(category="", notes="") \
        .to_csv(out_ann, index=False, encoding="utf-8-sig")
    shuffled[["job_id", "group"]].assign(batch="train")[["job_id", "batch", "group"]] \
        .to_csv(out_plan, index=False, encoding="utf-8-sig")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args()
    df = pd.read_csv(CLASSIFIED, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    for c in ("validated_category", "predicted_category"):
        df[c] = df[c].replace("", pd.NA)
    chosen = pick_round2(df, a.n, a.seed)
    write_round2(chosen, seed=a.seed)
    print(f"{len(chosen)} annonces choisies pour le tour 2 :")
    print(chosen["group"].value_counts().to_string())
    print(f"\nA annoter : {OUT_ANN}\nPlan (ne pas montrer aux annotateurs) : {OUT_PLAN}")


if __name__ == "__main__":
    main()