"""Evaluation approfondie (python -m src.machine_learning.evaluate).

Avec ~300 annonces, un test de 20 % (~60) est bruite. On evalue donc surtout
par validation croisee REPETEE sur toutes les annonces, avec :
  - une baseline (classe majoritaire) pour savoir si le modele apprend vraiment
  - des predictions "out-of-fold" -> rapport par classe, matrice de confusion, erreurs
  - un intervalle de confiance bootstrap sur le Macro F1
  - une courbe d'apprentissage (faut-il plus de donnees ?)
  - les termes les plus influents par classe (explicabilite)
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict,
                                     cross_validate, learning_curve)

from .config import CATEGORIES, REPORT_DIR, SEED
from .train import MODEL_NAMES, build_pipeline, filter_small_classes, load_labeled, make_text

def repeated_cv(X, y, k, repeats=3):
    cv = RepeatedStratifiedKFold(n_splits=k, n_repeats=repeats, random_state=SEED)
    scoring = {"accuracy": "accuracy", "balanced_acc": "balanced_accuracy", "macro_f1": "f1_macro"}
    rows = []
    for name in ["baseline_majorite"] + MODEL_NAMES:
        est = DummyClassifier(strategy="most_frequent") if name == "baseline_majorite" else build_pipeline(name)
        r = cross_validate(est, X, y, cv=cv, scoring=scoring)
        rows.append({"model": name, **{f"{m}_{s}": getattr(r[f"test_{m}"], s)()
                                       for m in scoring for s in ("mean", "std")}})
    return pd.DataFrame(rows).sort_values("macro_f1_mean", ascending=False).reset_index(drop=True)


def bootstrap_ci(y_true, y_pred, labels, n=1000):
    rng = np.random.default_rng(SEED)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y_true), len(y_true))
        vals.append(f1_score(y_true[i], y_pred[i], labels=labels, average="macro", zero_division=0))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def plot_confusion(cm, labels, path):
    norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=40, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center",
                    color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xlabel("Predit"); ax.set_ylabel("Reel")
    ax.set_title("Matrice de confusion (out-of-fold, couleur = % de la ligne)")
    fig.colorbar(im); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_learning_curve(pipe, X, y, k, path):
    sizes, _, val = learning_curve(pipe, X, y, cv=StratifiedKFold(k, shuffle=True, random_state=SEED),
                                   scoring="f1_macro", train_sizes=[0.3, 0.5, 0.7, 1.0])
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.errorbar(sizes, val.mean(axis=1), yerr=val.std(axis=1), marker="o")
    ax.set_xlabel("Nombre d'annonces d'entrainement"); ax.set_ylabel("Macro F1 (validation)")
    ax.set_title("Courbe d'apprentissage"); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def top_terms(X, y, n=10):
    """Termes les plus influents par classe (regression logistique ajustee sur tout le corpus)."""
    pipe = build_pipeline("logistic_regression").fit(X, y)
    names = np.array(pipe.named_steps["tfidf"].get_feature_names_out())
    clf = pipe.named_steps["clf"]
    rows = []
    for ci, cls in enumerate(clf.classes_):
        coef = clf.coef_[ci] if len(clf.classes_) > 2 else clf.coef_[0] * (1 if ci else -1)
        for t in names[np.argsort(coef)[::-1][:n]]:
            rows.append({"category": cls, "term": t})
    return pd.DataFrame(rows)


def main():
    df, untrained = filter_small_classes(load_labeled())
    X, y = make_text(df), df["category"]
    counts = y.value_counts()
    k = int(min(5, counts.min())) if len(counts) else 0
    if len(df) < 40 or len(counts) < 2 or k < 2:
        print("Donnees insuffisantes pour evaluer : annote davantage ou fusionne les petites classes.")
        return
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    labels = [c for c in CATEGORIES if c in counts.index]

    # 1. comparaison avec baseline, CV repetee
    res = repeated_cv(X, y, k)
    res.to_csv(REPORT_DIR / "model_comparison.csv", index=False)
    print(f"=== Validation croisee repetee ({k} plis x 3) ===\n{res.round(3).to_string()}\n")
    best = next(m for m in res["model"] if m != "baseline_majorite")

    # 2. predictions out-of-fold du meilleur modele
    oof = cross_val_predict(build_pipeline(best), X, y,
                            cv=StratifiedKFold(k, shuffle=True, random_state=SEED))
    report = classification_report(y, oof, labels=labels, zero_division=0)
    (REPORT_DIR / "classification_report_oof.txt").write_text(report, encoding="utf-8")
    cm = confusion_matrix(y, oof, labels=labels)
    pd.DataFrame(cm, index=labels, columns=labels).to_csv(REPORT_DIR / "confusion_matrix_oof.csv")
    plot_confusion(cm, labels, REPORT_DIR / "confusion_matrix_oof.png")
    print(f"=== Meilleur modele : {best} (predictions out-of-fold) ===\n{report}")

    # 3. IC bootstrap
    lo, hi = bootstrap_ci(y, oof, labels)
    mf1 = f1_score(y, oof, labels=labels, average="macro", zero_division=0)
    print(f"Macro F1 = {mf1:.3f}  IC95% bootstrap = [{lo:.3f} ; {hi:.3f}]\n")

    # 4. erreurs pour l'analyse qualitative
    err = df.assign(predicted=oof)
    err = err[err["category"] != err["predicted"]][["job_id", "title", "category", "predicted"]]
    err.to_csv(REPORT_DIR / "errors_oof.csv", index=False, encoding="utf-8-sig")
    print(f"{len(err)} erreurs -> errors_oof.csv")
    if len(err):
        print("Paires les plus confondues (reel -> predit) :")
        print(err.groupby(["category", "predicted"]).size().sort_values(ascending=False).head(5).to_string(), "\n")

    # 5. courbe d'apprentissage + termes influents
    plot_learning_curve(build_pipeline(best), X, y, k, REPORT_DIR / "learning_curve.png")
    top_terms(X, y).to_csv(REPORT_DIR / "top_terms.csv", index=False, encoding="utf-8-sig")

    (REPORT_DIR / "evaluation_summary.json").write_text(json.dumps(
        {"best_model": best, "n_samples": int(len(df)), "cv_splits": k,
         "oof_macro_f1": float(mf1), "bootstrap_ci95": [lo, hi],
         "untrained_classes": untrained,
         "class_counts": {c: int(counts[c]) for c in labels}}, indent=2), encoding="utf-8")
    print(f"Rapports ecrits dans {REPORT_DIR}")


if __name__ == "__main__":
    main()