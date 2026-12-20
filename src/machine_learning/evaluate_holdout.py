"""Evaluation sur le jeu de test mis de cote (python -m src.machine_learning.evaluate_holdout).

Entrainement sur labels.csv, evaluation sur test_labels.csv (jamais vu a l'entrainement).
Le modele "retenu" est choisi par validation croisee sur le TRAIN seulement ; les scores des
autres modeles sont donnes a titre de comparaison, sans servir a choisir.
Ecrit : holdout_summary.json, holdout_comparison.csv, holdout_report.txt, holdout_confusion.csv/.png,
        holdout_errors.csv dans data/processed/ml_reports/.
"""
import json

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score)

from .config import CATEGORIES, LABELS_FILE, REPORT_DIR
from .evaluate import bootstrap_ci, plot_confusion
from .merge_labels import TEST_FILE
from .train import MODEL_NAMES, build_pipeline, compare_models, filter_small_classes, load_labeled, make_text


def run_holdout(train_path=LABELS_FILE, test_path=TEST_FILE, report_dir=REPORT_DIR):
    train_all, untrained = filter_small_classes(load_labeled(train_path))
    test = load_labeled(test_path)
    leak = set(train_all["job_id"]) & set(test["job_id"])
    if leak:
        raise RuntimeError(f"Fuite : {len(leak)} annonces sont a la fois dans le train et le test.")
    X_tr, y_tr, X_te, y_te = make_text(train_all), train_all["category"], make_text(test), test["category"]

    k = int(min(5, y_tr.value_counts().min()))
    if k < 2:
        raise ValueError("Une classe a moins de 2 exemples dans le train : annoter davantage.")
    cv = compare_models(X_tr, y_tr, k)                    # choix du modele sur le train uniquement
    chosen = cv.loc[0, "model"]

    labels = [c for c in CATEGORIES if c in set(y_te) | set(y_tr)]
    rows, preds = [], {}
    for name in ["baseline_majorite"] + MODEL_NAMES:
        est = DummyClassifier(strategy="most_frequent") if name == "baseline_majorite" else build_pipeline(name)
        p = est.fit(X_tr, y_tr).predict(X_te)
        preds[name] = p
        rows.append({"model": name, "chosen": name == chosen,
                     "accuracy": accuracy_score(y_te, p), "balanced_acc": balanced_accuracy_score(y_te, p),
                     "macro_f1": f1_score(y_te, p, labels=labels, average="macro", zero_division=0)})
    comp = pd.DataFrame(rows)

    p = preds[chosen]
    lo, hi = bootstrap_ci(y_te, p, labels)
    report = classification_report(y_te, p, labels=labels, zero_division=0)
    cm = confusion_matrix(y_te, p, labels=labels)
    err = test.assign(predicted=p)
    err = err[err["category"] != err["predicted"]][["job_id", "title", "category", "predicted"]]

    report_dir.mkdir(parents=True, exist_ok=True)
    comp.to_csv(report_dir / "holdout_comparison.csv", index=False)
    (report_dir / "holdout_report.txt").write_text(report, encoding="utf-8")
    pd.DataFrame(cm, index=labels, columns=labels).to_csv(report_dir / "holdout_confusion.csv")
    plot_confusion(cm, labels, report_dir / "holdout_confusion.png")
    err.to_csv(report_dir / "holdout_errors.csv", index=False, encoding="utf-8-sig")
    summary = {"chosen_model": chosen, "n_train": len(train_all), "n_test": len(test), "cv_splits": k,
               "test_accuracy": float(comp.loc[comp.model == chosen, "accuracy"].iloc[0]),
               "test_macro_f1": float(comp.loc[comp.model == chosen, "macro_f1"].iloc[0]),
               "bootstrap_ci95_macro_f1": [lo, hi], "untrained_classes": untrained,
               "test_class_counts": {c: int((y_te == c).sum()) for c in labels}}
    (report_dir / "holdout_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary, comp, report, err


def main():
    s, comp, report, err = run_holdout()
    print(f"Train : {s['n_train']} annonces | Test : {s['n_test']} annonces (jamais vues)")
    print(f"Modele retenu (CV sur le train) : {s['chosen_model']}\n")
    print(comp.round(3).to_string(index=False))
    print(f"\nTest -> accuracy={s['test_accuracy']:.3f} | macro F1={s['test_macro_f1']:.3f} "
          f"IC95% bootstrap=[{s['bootstrap_ci95_macro_f1'][0]:.3f} ; {s['bootstrap_ci95_macro_f1'][1]:.3f}]\n")
    print(report)
    small = {c: n for c, n in s["test_class_counts"].items() if n < 10}
    if small:
        print(f"[!] Classes avec moins de 10 annonces dans le test (scores instables) : {small}")
    print(f"{len(err)} erreurs -> holdout_errors.csv ; rapports dans {REPORT_DIR}")


if __name__ == "__main__":
    main()