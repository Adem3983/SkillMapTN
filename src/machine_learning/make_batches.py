"""Prepare les lots d'annotation (python -m src.machine_learning.make_batches).

A lancer apres `monitor export-cleaned` et `predict_corpus` (lit classified_jobs.csv).

Deux lots, tires parmi les annonces NON etiquetees :
  - TEST  : tirage purement aleatoire (representatif). A annoter a la main et a ne JAMAIS
            utiliser pour entrainer : c'est la mesure honnete hors echantillon.
  - TRAIN : tirage par quotas sur la categorie PREDITE (pour trouver les classes rares) +
            un petit groupe repere par mots-cles (la classe "Systems & Networks" n'est jamais
            predite). Les predictions ne figurent dans aucun fichier d'annotation.

Ecrit dans data/annotated/ :
  annotation_M1.csv ... annotation_M5.csv   job_id, title, description, category (vide), notes
  batch_plan.csv                            job_id, batch (test/train), members, shared
Les lots sont melanges : un annotateur ne sait pas si une annonce est du test ou du train.
Les {N_SHARED} premieres annonces du test sont annotees par M3 ET M4 (kappa de Cohen).
Rien n'est ecrase si des fichiers d'annotation existent deja.
"""
import argparse
import re

import pandas as pd

from .config import ANNOTATED_DIR, CATEGORIES, ROOT, SEED

CLASSIFIED = ROOT / "data" / "processed" / "classified_jobs.csv"
N_MEMBERS = 5
PAIR = (3, 4)
N_SHARED = 15
MIN_TEXT = 150                      # caracteres : on n'annote pas un texte quasi vide

# parts du lot TRAIN, par categorie predite ; le reste va au groupe mots-cles
QUOTAS = {"Data & BI": 0.25, "Software Development": 0.15, "Cloud / DevOps / Cybersecurity": 0.20,
          "Embedded & IoT": 0.15, "Non-IT": 0.10}          # total 0.85 -> 0.15 pour les mots-cles
NETWORK_KEYWORDS = ["reseau", "reseaux", "network", "cisco", "vlan", "routage", "routing", "firewall",
                    "pare-feu", "active directory", "windows server", "linux", "administrateur systeme",
                    "sysadmin", "supervision", "nagios", "zabbix", "vmware", "virtualisation", "tcp/ip",
                    "infrastructure", "helpdesk", "support technique"]


def _norm(s):
    return (s.str.lower().str.normalize("NFKD").str.encode("ascii", "ignore").str.decode("ascii"))


def keyword_hits(df, keywords=NETWORK_KEYWORDS):
    text = _norm(df["title"].fillna("") + " " + df["description"].fillna(""))
    return sum(text.str.contains(re.escape(k), regex=True) for k in keywords)


def pick_batches(df, n_test=100, n_train=200, seed=SEED):
    """df : classified_jobs.csv. Retourne un DataFrame (job_id, title, description, batch)."""
    pool = df[df["validated_category"].isna() & df["predicted_category"].notna()].copy()
    pool = pool[(pool["description"].str.len() >= MIN_TEXT)].drop_duplicates("job_id")
    if len(pool) < n_test + n_train:
        raise ValueError(f"Seulement {len(pool)} annonces disponibles pour {n_test + n_train} demandees.")

    test = pool.sample(n_test, random_state=seed)
    rest = pool.drop(test.index)

    n_kw = n_train - sum(int(n_train * q) for q in QUOTAS.values())
    chosen = []
    kw = rest.assign(_hits=keyword_hits(rest))
    kw = kw[kw["_hits"] >= 2].sample(frac=1, random_state=seed).sort_values("_hits", ascending=False, kind="stable")
    kw = kw.head(n_kw)
    chosen.append(kw)
    rest = rest.drop(kw.index)
    for cat, q in QUOTAS.items():
        part = rest[rest["predicted_category"] == cat]
        take = part.sample(min(int(n_train * q), len(part)), random_state=seed)
        chosen.append(take)
        rest = rest.drop(take.index)
    train = pd.concat(chosen)
    if len(train) < n_train:                         # categories rares epuisees : complete au hasard
        train = pd.concat([train, rest.sample(n_train - len(train), random_state=seed)])

    cols = ["job_id", "title", "description"]
    return pd.concat([test[cols].assign(batch="test"), train[cols].assign(batch="train")], ignore_index=True)


def write_batches(batches, out_dir=ANNOTATED_DIR, seed=SEED):
    existing = [out_dir / f"annotation_M{m}.csv" for m in range(1, N_MEMBERS + 1) if (out_dir / f"annotation_M{m}.csv").exists()]
    if existing:
        raise FileExistsError("Fichiers d'annotation deja presents, rien n'est ecrase : "
                              + ", ".join(p.name for p in existing))
    out_dir.mkdir(parents=True, exist_ok=True)
    test = batches[batches["batch"] == "test"]
    shared_ids = set(test["job_id"].head(N_SHARED))
    mixed = batches.sample(frac=1, random_state=seed).reset_index(drop=True)
    plan = {r.job_id: {"job_id": r.job_id, "batch": r.batch, "members": [], "shared": r.job_id in shared_ids}
            for r in mixed.itertuples()}
    shared = mixed[mixed["job_id"].isin(shared_ids)]
    others = mixed[~mixed["job_id"].isin(shared_ids)].reset_index(drop=True)   # annotees une seule fois
    parts = {}
    for m in range(1, N_MEMBERS + 1):
        part = others.iloc[m - 1::N_MEMBERS]
        if m in PAIR:                                  # les annonces communes : M3 et M4 seulement
            part = pd.concat([part, shared.sample(frac=1, random_state=m)])
        parts[m] = part
        for j in part["job_id"]:
            plan[j]["members"].append(f"M{m}")
    for m, part in parts.items():
        part[["job_id", "title", "description"]].assign(category="", notes="") \
            .to_csv(out_dir / f"annotation_M{m}.csv", index=False, encoding="utf-8-sig")
    plan_df = pd.DataFrame(plan.values())
    plan_df["members"] = plan_df["members"].map(" ".join)
    plan_df.to_csv(out_dir / "batch_plan.csv", index=False, encoding="utf-8-sig")
    return {m: len(p) for m, p in parts.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-test", type=int, default=100)
    ap.add_argument("--n-train", type=int, default=200)
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args()
    df = pd.read_csv(CLASSIFIED, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    df["validated_category"] = df["validated_category"].replace("", pd.NA)
    df["predicted_category"] = df["predicted_category"].replace("", pd.NA)
    batches = pick_batches(df, a.n_test, a.n_train, a.seed)
    sizes = write_batches(batches, seed=a.seed)
    print(f"{len(batches)} annonces choisies ({a.n_test} test + {a.n_train} train), "
          f"{N_SHARED} annotees deux fois (M{PAIR[0]} et M{PAIR[1]}).")
    for m, n in sizes.items():
        print(f"  annotation_M{m}.csv : {n} annonces")
    print(f"\nPlan (a NE PAS montrer aux annotateurs) : {ANNOTATED_DIR / 'batch_plan.csv'}")


if __name__ == "__main__":
    main()