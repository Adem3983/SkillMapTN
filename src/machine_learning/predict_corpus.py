"""Classe tout un fichier d'annonces (python -m src.machine_learning.predict_corpus).

Sorties :
  data/processed/classified_jobs.csv   toutes les annonces + predicted_category, confidence
                                       (+ validated_category si l'annonce figure dans labels.csv)
  data/annotated/annotation_queue.csv  annonces NON etiquetees, de la moins sure a la plus sure,
                                       au format de labels.csv (category vide a remplir).
                                       La prediction n'y figure pas volontairement : annoter a l'aveugle
                                       evite de valider par reflexe la reponse du modele.

Options :  --input autre_fichier.csv   (colonnes job_id, title, description)
"""
import argparse
from pathlib import Path

import pandas as pd

from .classifier import classify_jobs
from .config import ANNOTATED_DIR, CLEANED_JOBS, CATEGORIES, LABELS_FILE, ROOT
from .train import load_labeled

OUT_CLASSIFIED = ROOT / "data" / "processed" / "classified_jobs.csv"
OUT_QUEUE = ANNOTATED_DIR / "annotation_queue.csv"
LOW_CONFIDENCE = 0.40


def classify_file(input_path=CLEANED_JOBS, output=OUT_CLASSIFIED, queue=OUT_QUEUE,
                  labels_path=LABELS_FILE, model_path=None):
    """Retourne (dataframe classe, nombre d'annonces sans texte ignorees)."""
    df = pd.read_csv(input_path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    missing = {"job_id", "title", "description"} - set(df.columns)
    if missing:
        raise ValueError(f"Colonnes manquantes dans {input_path} : {sorted(missing)}")
    df = df.drop_duplicates("job_id").reset_index(drop=True)

    has_text = (df["title"].str.strip() != "") | (df["description"].str.strip() != "")
    preds = classify_jobs(df.loc[has_text, ["job_id", "title", "description"]].to_dict("records"),
                          model_path=model_path)
    p = pd.DataFrame(preds).rename(columns={"category": "predicted_category"})
    df = df.merge(p, on="job_id", how="left")

    labeled = pd.DataFrame(columns=["job_id", "category"])
    if labels_path and labels_path.exists():
        labeled = load_labeled(labels_path)[["job_id", "category"]]
    test_path = labels_path.with_name("test_labels.csv") if labels_path else None
    if test_path is not None and test_path.exists():          # le jeu de test ne doit jamais etre re-tire
        labeled = pd.concat([labeled, load_labeled(test_path)[["job_id", "category"]]],
                            ignore_index=True).drop_duplicates("job_id")
    df = df.merge(labeled.rename(columns={"category": "validated_category"}), on="job_id", how="left")

    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False, encoding="utf-8-sig")

    todo = df[df["validated_category"].isna() & df["predicted_category"].notna()]
    todo = todo.sort_values("confidence")[["job_id", "title", "description"]].assign(category="")
    queue.parent.mkdir(parents=True, exist_ok=True)
    todo.to_csv(queue, index=False, encoding="utf-8-sig")
    return df, int((~has_text).sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default=str(CLEANED_JOBS))
    args = ap.parse_args()
    df, skipped = classify_file(Path(args.input))

    done = df[df["predicted_category"].notna()]
    print(f"{len(df)} annonces lues, {len(done)} classees, {skipped} ignorees (texte vide).")
    print("Categories predites :\n" + done["predicted_category"].value_counts().to_string())
    print(f"\nScore relatif moyen : {done['confidence'].astype(float).mean():.2f} ; "
          f"{int((done['confidence'].astype(float) < LOW_CONFIDENCE).sum())} annonces sous {LOW_CONFIDENCE}")
    both = done[done["validated_category"].notna()]
    if len(both):
        print(f"\n[!] {len(both)} annonces deja etiquetees ont servi a l'entrainement : "
              "leur accord avec le modele n'est PAS une mesure de performance.")
    n_q = int(df["validated_category"].isna().sum() - skipped)
    print(f"\n{OUT_CLASSIFIED}\n{OUT_QUEUE} ({max(n_q, 0)} annonces a etiqueter)")


if __name__ == "__main__":
    main()