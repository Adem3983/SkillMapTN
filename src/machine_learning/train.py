"""Entrainement et comparaison des classifieurs (python -m src.machine_learning.train).

Protocole sans fuite de donnees :
  1. split train/test stratifie (seed fixe) ; le test n'est utilise qu'une fois
  2. comparaison des 3 modeles par validation croisee stratifiee sur le TRAIN
  3. le TF-IDF est dans le Pipeline : reajuste a chaque pli
  4. meilleur modele (Macro F1) evalue sur le TEST
  5. modele final reentraine sur toutes les annonces etiquetees puis sauvegarde
"""
import json
import argparse
from datetime import datetime
from .config import (CATEGORIES, CLEANED_JOBS, LABELS_FILE, MODEL_DIR, MODEL_FILE,
                     REPORT_DIR, SEED, normalize_label)

import joblib
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from .config import CATEGORIES, LABELS_FILE, MODEL_DIR, MODEL_FILE, REPORT_DIR, SEED, normalize_label

FR_STOPWORDS = ["le", "la", "les", "un", "une", "des", "du", "de", "et", "en", "au", "aux",
                "pour", "par", "sur", "dans", "avec", "est", "sont", "nous", "vous", "ce",
                "cette", "qui", "que", "ou", "se", "sa", "son", "ses", "d", "l"]
EN_STOPWORDS = ["the", "a", "an", "and", "of", "to", "in", "for", "with", "on", "is", "are",
                "we", "you", "our", "will", "be", "as", "at", "or", "by"]
MODEL_NAMES = ["naive_bayes", "logistic_regression", "linear_svm"]
MIN_EXAMPLES = 6      # sous ce nombre d'annonces, une classe n'est pas apprise


def make_text(df):
    """Titre (2 fois, pour lui donner du poids) + description."""
    t = df["title"].fillna("")
    return (t + ". " + t + ". " + df["description"].fillna("")).str.strip()


def build_pipeline(model_name):
    models = {
        "naive_bayes": MultinomialNB(alpha=0.5),
        "logistic_regression": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED),
        "linear_svm": LinearSVC(class_weight="balanced", random_state=SEED),
    }
    tfidf = TfidfVectorizer(lowercase=True, strip_accents="unicode", ngram_range=(1, 2),
                            sublinear_tf=True, min_df=2, max_df=0.9,
                            stop_words=FR_STOPWORDS + EN_STOPWORDS)
    return Pipeline([("tfidf", tfidf), ("clf", models[model_name])])


def _read_labels_file(path):
    """Detecte le separateur a partir de la ligne d'en-tete (, ; ou tabulation) puis lit le fichier."""
    with open(path, encoding="utf-8-sig") as f:
        header = f.readline()
    sep = max([",", ";", "\t"], key=header.count)
    d = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig", sep=sep)
    d.columns = [c.strip().lower() for c in d.columns]      # "Title " -> "title"
    return d

def load_labeled(path=LABELS_FILE):
    """Lit labels.csv, normalise les etiquettes et signale les lignes inutilisables."""
    df = _read_labels_file(path)

    # title / description absents : on les recupere depuis cleaned_jobs.csv via job_id
    if "job_id" in df.columns and not {"title", "description"} <= set(df.columns) and CLEANED_JOBS.exists():
        src = pd.read_csv(CLEANED_JOBS, dtype=str, keep_default_na=False)[["job_id", "title", "description"]]
        df = df.drop(columns=[c for c in ("title", "description") if c in df.columns]) \
               .merge(src, on="job_id", how="left").fillna("")
        print("[i] title/description recuperes depuis cleaned_jobs.csv")

    manquantes = {"job_id", "title", "description", "category"} - set(df.columns)
    if manquantes:
        raise ValueError(f"Colonnes manquantes dans {path.name} : {sorted(manquantes)}. "
                         f"Colonnes trouvees : {list(df.columns)}")

    raw = df["category"].str.strip()
    df["category"] = df["category"].map(normalize_label)
    n_vides = int((raw == "").sum())
    invalides = sorted(set(raw[df["category"].isna() & (raw != "")]))
    if n_vides:
        print(f"[!] {n_vides} lignes sans categorie (ignorees)")
    if invalides:
        print(f"[!] Etiquettes invalides (ignorees) : {invalides}\n    Autorisees : {CATEGORIES}")
    df = df.dropna(subset=["category"]).drop_duplicates("job_id")
    df = df[make_text(df).str.len() > 0]
    return df.reset_index(drop=True)

def filter_small_classes(df, min_examples=MIN_EXAMPLES):
    """Retire les classes trop petites pour etre apprises ; retourne (df filtre, {classe: effectif})."""
    counts = df["category"].value_counts()
    small = {k: int(v) for k, v in counts[counts < min_examples].items()}
    if small:
        print(f"[!] Classes NON apprises (moins de {min_examples} exemples) : {small}\n"
              "    Elles restent des etiquettes valides mais le modele ne les predira pas.\n")
    return df[~df["category"].isin(small)].reset_index(drop=True), small


def compare_models(X, y, n_splits):
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    rows = []
    for name in MODEL_NAMES:
        r = cross_validate(build_pipeline(name), X, y, cv=cv,
                           scoring={"acc": "accuracy", "f1": "f1_macro"})
        rows.append({"model": name,
                     "cv_accuracy_mean": r["test_acc"].mean(), "cv_accuracy_std": r["test_acc"].std(),
                     "cv_macro_f1_mean": r["test_f1"].mean(), "cv_macro_f1_std": r["test_f1"].std()})
    return pd.DataFrame(rows).sort_values("cv_macro_f1_mean", ascending=False).reset_index(drop=True)


def main(forced_model=None, with_test=False):
    df_all = load_labeled()
    print(f"{len(df_all)} annonces etiquetees.\nDistribution complete :\n"
          f"{df_all['category'].value_counts().to_string()}\n")
    df, untrained = filter_small_classes(df_all)
    X, y = make_text(df), df["category"]
    counts = y.value_counts()
    if len(df) < 40 or len(counts) < 2:
        print("Donnees insuffisantes pour un entrainement fiable : annote davantage.")
        return
    peu = counts[counts < 10]
    if len(peu):
        print(f"[!] Classes avec moins de 10 exemples (resultats instables) : {list(peu.index)}\n")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    n_splits = int(min(5, y_tr.value_counts().min()))
    if n_splits < 2:
        print("Une classe a trop peu d'exemples dans le train pour la validation croisee.")
        return

    cv_res = compare_models(X_tr, y_tr, n_splits)
    cv_res.to_csv(REPORT_DIR / "cv_results.csv", index=False)
    print(f"Validation croisee ({n_splits} plis, sur le train) :\n{cv_res.round(3).to_string()}\n")
    best = forced_model or cv_res.loc[0, "model"]
    if forced_model:
        print(f"Modele impose en ligne de commande : {best}\n")

    pipe = build_pipeline(best).fit(X_tr, y_tr)
    pred = pipe.predict(X_te)
    labels = [c for c in CATEGORIES if c in set(y)]
    metrics = {"best_model": best, "n_train": len(X_tr), "n_test": len(X_te),
               "test_accuracy": float(accuracy_score(y_te, pred)),
               "test_macro_f1": float(f1_score(y_te, pred, labels=labels, average="macro", zero_division=0))}
    cm = pd.DataFrame(confusion_matrix(y_te, pred, labels=labels), index=labels, columns=labels)
    cm.to_csv(REPORT_DIR / "confusion_matrix_test.csv")
    report = classification_report(y_te, pred, labels=labels, zero_division=0)
    (REPORT_DIR / "classification_report_test.txt").write_text(report, encoding="utf-8")
    print(f"Meilleur modele : {best}\nTEST -> accuracy={metrics['test_accuracy']:.3f} "
          f"| macro F1={metrics['test_macro_f1']:.3f}\n\n{report}")

    X_fit, y_fit, n_extra = X, y, 0
    test_file = LABELS_FILE.with_name("test_labels.csv")
    if with_test:
        if test_file.exists():
            extra = load_labeled(test_file)
            extra = extra[~extra["job_id"].isin(df_all["job_id"])]
            full, _ = filter_small_classes(pd.concat([df_all, extra], ignore_index=True))
            X_fit, y_fit, n_extra = make_text(full), full["category"], len(extra)
            print(f"Modele final entraine aussi sur {n_extra} annonces du jeu de test : "
                  "ses scores de test ne sont plus une mesure honnete (utiliser ceux de evaluate_holdout).")
        else:
            print("[!] --with-test demande mais test_labels.csv est introuvable : ignore.")
    final = build_pipeline(best).fit(X_fit, y_fit)
    meta = {"model": best, "labels": [str(c) for c in final.classes_], "n_samples": int(len(X_fit)), "includes_test_set": n_extra > 0,
            "untrained_classes": untrained, "trained_at": datetime.now().isoformat(timespec="seconds"),
            "sklearn_version": sklearn.__version__, "seed": SEED, "test_metrics": metrics}
    joblib.dump({"pipeline": final, "meta": meta}, MODEL_FILE)
    (REPORT_DIR / "metrics.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Modele sauvegarde : {MODEL_FILE}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Entrainement des classifieurs")
    ap.add_argument("--model", choices=MODEL_NAMES, help="imposer le modele final (sinon : meilleur en CV)")
    ap.add_argument("--with-test", action="store_true",
                    help="entrainer le modele FINAL aussi sur test_labels.csv (apres l'evaluation finale)")
    a = ap.parse_args()
    main(a.model, a.with_test)