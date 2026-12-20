"""Fusionne les annotations terminees (python -m src.machine_learning.merge_labels).

Entrees  : data/annotated/annotation_M1..M5.csv (colonne `category` remplie) + batch_plan.csv
Sorties  : - les annonces du lot TRAIN sont AJOUTEES a labels.csv (sauvegarde horodatee avant)
           - les annonces du lot TEST vont dans test_labels.csv (jamais dans labels.csv)
Garanties : une etiquette invalide ou vide est signalee et ignoree ; une annonce annotee
            differemment par deux personnes est exclue et signalee ; relancer la commande
            n'ajoute rien de plus (idempotent).
"""
import argparse
import glob
from datetime import datetime

import pandas as pd

from .config import ANNOTATED_DIR, LABELS_FILE, normalize_label
from .train import _read_labels_file

PLAN_FILE = ANNOTATED_DIR / "batch_plan.csv"
TEST_FILE = ANNOTATED_DIR / "test_labels.csv"
COLS = ["job_id", "title", "description", "category"]


def read_annotations(ann_dir=ANNOTATED_DIR, pattern="annotation_M*.csv"):
    frames = []
    for path in sorted(glob.glob(str(ann_dir / pattern))):
        d = _read_labels_file(path)
        d["member"] = path.rsplit("annotation_", 1)[1].split(".")[0]
        frames.append(d)
    if not frames:
        raise FileNotFoundError(f"Aucun fichier {pattern} dans {ann_dir}")
    return pd.concat(frames, ignore_index=True)


def merge(ann_dir=ANNOTATED_DIR, labels_file=LABELS_FILE, test_file=TEST_FILE, plan_file=PLAN_FILE,
          pattern="annotation_M*.csv"):
    ann = read_annotations(ann_dir, pattern)
    ann["raw"] = ann["category"].str.strip()
    ann["category"] = ann["category"].map(normalize_label)
    empty = int((ann["raw"] == "").sum())
    invalid = ann[ann["category"].isna() & (ann["raw"] != "")]
    ann = ann.dropna(subset=["category"])

    n_cat = ann.groupby("job_id")["category"].nunique()
    conflicts = sorted(n_cat[n_cat > 1].index)
    ann = ann[~ann["job_id"].isin(conflicts)].drop_duplicates("job_id")

    plan = pd.read_csv(plan_file, dtype=str, keep_default_na=False, encoding="utf-8-sig")[["job_id", "batch"]]
    ann = ann.merge(plan, on="job_id", how="left")
    unknown = ann[ann["batch"].isna() | ~ann["batch"].isin(["train", "test"])]
    ann = ann.drop(unknown.index)

    train, test = ann[ann["batch"] == "train"][COLS], ann[ann["batch"] == "test"][COLS]

    old = _read_labels_file(labels_file)
    new_train = train[~train["job_id"].isin(old["job_id"])]
    old_test = _read_labels_file(test_file) if test_file.exists() else pd.DataFrame(columns=COLS)
    new_test = test[~test["job_id"].isin(old_test["job_id"])]

    all_train_ids = set(old["job_id"]) | set(new_train["job_id"])
    all_test_ids = set(old_test["job_id"]) | set(new_test["job_id"])
    if all_train_ids & all_test_ids:                      # ne doit jamais arriver
        raise RuntimeError(f"Fuite test/train : {sorted(all_train_ids & all_test_ids)[:5]}")

    if len(new_train):
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        old.to_csv(labels_file.with_name(f"labels_before_merge_{stamp}.csv"), index=False, encoding="utf-8-sig")
        pd.concat([old[COLS], new_train], ignore_index=True).to_csv(labels_file, index=False, encoding="utf-8-sig")
    if len(new_test):
        pd.concat([old_test[COLS], new_test], ignore_index=True).to_csv(test_file, index=False, encoding="utf-8-sig")

    return {"added_train": len(new_train), "added_test": len(new_test), "empty": empty,
            "invalid": sorted(set(invalid["raw"])), "conflicts": conflicts,
            "unknown_to_plan": sorted(unknown["job_id"]), "train_new": new_train, "test_new": new_test}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pattern", default="annotation_M*.csv", help="fichier(s) a fusionner (ex: annotation_round2.csv)")
    ap.add_argument("--plan", default=PLAN_FILE.name, help="plan des lots (ex: batch_plan_round2.csv)")
    a = ap.parse_args()
    r = merge(pattern=a.pattern, plan_file=ANNOTATED_DIR / a.plan)
    print(f"{r['added_train']} annonces ajoutees a labels.csv (train), "
          f"{r['added_test']} ajoutees a test_labels.csv (test).")
    if r["empty"]:
        print(f"[!] {r['empty']} lignes sans categorie (ignorees)")
    if r["invalid"]:
        print(f"[!] Etiquettes invalides ignorees : {r['invalid']}")
    if r["conflicts"]:
        print(f"[!] Annotations contradictoires, annonces exclues : {r['conflicts']}")
    if r["unknown_to_plan"]:
        print(f"[!] job_id absents de batch_plan.csv, ignores : {r['unknown_to_plan'][:10]}")
    if r["added_train"]:
        print("\nDistribution des lignes ajoutees (train) :\n" + r["train_new"]["category"].value_counts().to_string())
    if r["added_test"]:
        print("\nDistribution du jeu de test :\n" + r["test_new"]["category"].value_counts().to_string())
    print("\nEtape suivante : python -m src.machine_learning.train")


if __name__ == "__main__":
    main()