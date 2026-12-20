"""Page Streamlit du module Machine Learning (Membre 3).

Lancer :  streamlit run app/ml_classification.py
(le fichier peut ensuite etre deplace dans app/pages/ par la personne qui assemble l'application)
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # racine du depot -> import src.*

import pandas as pd
import streamlit as st

from src.machine_learning.classifier import ModelNotFoundError, classify_jobs, load_model
from src.machine_learning.config import REPORT_DIR

LOW_CONFIDENCE = 0.40     # seuil d'affichage d'un avertissement (score relatif, non calibre)

st.set_page_config(page_title="SkillMap TN - Classification", layout="wide")
st.title("Classification des annonces")


@st.cache_data
def read_csv(name):
    p = REPORT_DIR / name
    return pd.read_csv(p, encoding="utf-8-sig") if p.exists() else None


def read_json(name):
    p = REPORT_DIR / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


try:
    _, meta = load_model()
except ModelNotFoundError:
    st.error("Modele introuvable. Lancer dans un terminal : `python -m src.machine_learning.train`")
    st.stop()

untrained = meta.get("untrained_classes", {})
c1, c2, c3 = st.columns(3)
c1.metric("Modele", meta.get("model", "?"))
c2.metric("Annonces d'entrainement", meta.get("n_samples", "?"))
c3.metric("Entraine le", str(meta.get("trained_at", "?"))[:10])
if untrained:
    st.caption("Classes non apprises (trop peu d'exemples) : "
               + ", ".join(f"{k} ({v})" for k, v in untrained.items())
               + ". Le modele ne les predit jamais.")

tab_pred, tab_eval, tab_data = st.tabs(["Classer une annonce", "Evaluation", "Donnees et erreurs"])

# ---------------------------------------------------------------- 1. prediction
with tab_pred:
    title = st.text_input("Titre de l'annonce")
    description = st.text_area("Description", height=200)
    if st.button("Classer", type="primary"):
        try:
            res = classify_jobs([{"job_id": "demo", "title": title, "description": description}])[0]
        except ValueError:
            st.warning("Renseignez au moins un titre ou une description : sans texte, "
                       "le systeme ne peut pas conclure.")
        else:
            a, b = st.columns(2)
            a.metric("Categorie predite", res["category"])
            b.metric("Score relatif", f"{res['confidence']:.2f}")
            if res["confidence"] < LOW_CONFIDENCE:
                st.warning("Score faible : la prediction est peu fiable pour cette annonce.")
            st.caption("Le score n'est pas une probabilite calibree : il sert a comparer des annonces entre elles.")

# ---------------------------------------------------------------- 2. evaluation
with tab_eval:
    hold = read_json("holdout_summary.json")
    if hold:
        lo_h, hi_h = hold["bootstrap_ci95_macro_f1"]
        st.subheader("Resultat principal : jeu de test mis de cote")
        a, b, c = st.columns(3)
        a.metric("Macro F1", f"{hold['test_macro_f1']:.3f}")
        b.metric("Accuracy", f"{hold['test_accuracy']:.3f}")
        c.metric("IC 95 % (bootstrap)", f"[{lo_h:.2f} ; {hi_h:.2f}]")
        st.caption(f"{hold['n_test']} annonces jamais vues a l'entrainement ({hold['n_train']} annonces d'entrainement). "
                   f"Modele retenu par validation croisee sur le train : {hold['chosen_model']}.")
        hc = read_csv("holdout_comparison.csv")
        if hc is not None:
            st.dataframe(hc.round(3), hide_index=True)
        hp = REPORT_DIR / "holdout_confusion.png"
        if hp.exists():
            st.image(str(hp))
        he = read_csv("holdout_errors.csv")
        if he is not None:
            with st.expander(f"Erreurs sur le test ({len(he)})"):
                st.dataframe(he, hide_index=True)
        st.divider()
    summ = read_json("evaluation_summary.json")
    if summ is None:
        st.info("Aucun rapport. Lancer : `python -m src.machine_learning.evaluate`")
    else:
        lo, hi = summ["bootstrap_ci95"]
        st.subheader("Validation croisee (predictions out-of-fold)")
        a, b = st.columns(2)
        a.metric("Macro F1", f"{summ['oof_macro_f1']:.3f}")
        b.metric("IC 95 % (bootstrap)", f"[{lo:.2f} ; {hi:.2f}]")
        st.caption(f"{summ['n_samples']} annonces, {summ['cv_splits']} plis. "
                   "Intervalle large : le corpus etiquete est petit.")

        comp = read_csv("model_comparison.csv")
        if comp is not None:
            st.subheader("Comparaison des modeles (CV repetee, avec baseline)")
            st.dataframe(comp.round(3), hide_index=True)

        left, right = st.columns(2)
        png = REPORT_DIR / "confusion_matrix_oof.png"
        if png.exists():
            left.subheader("Matrice de confusion")
            left.image(str(png))
        rep = REPORT_DIR / "classification_report_oof.txt"
        if rep.exists():
            right.subheader("Rapport par classe")
            right.code(rep.read_text(encoding="utf-8"))
        lc = REPORT_DIR / "learning_curve.png"
        if lc.exists():
            right.subheader("Courbe d'apprentissage")
            right.image(str(lc))

        test = REPORT_DIR / "classification_report_test.txt"
        if test.exists():
            with st.expander("Jeu de test separe (indicatif)"):
                st.caption("Seulement ~22 annonces, 1 a 2 par classe rare : ces scores sont tres bruites.")
                st.code(test.read_text(encoding="utf-8"))

# ---------------------------------------------------------------- 3. donnees / erreurs
with tab_data:
    summ = read_json("evaluation_summary.json")
    if summ:
        st.subheader("Distribution des classes etiquetees")
        counts = pd.Series(summ["class_counts"], name="annonces")
        st.bar_chart(counts)
        st.caption("Desequilibre marque : c'est pourquoi la metrique principale est le Macro F1.")
    err = read_csv("errors_oof.csv")
    if err is not None:
        st.subheader(f"Erreurs ({len(err)})")
        st.dataframe(err, hide_index=True)
    terms = read_csv("top_terms.csv")
    if terms is not None:
        st.subheader("Termes les plus influents par categorie")
        cat = st.selectbox("Categorie", sorted(terms["category"].unique()))
        st.write(", ".join(terms.loc[terms["category"] == cat, "term"]))