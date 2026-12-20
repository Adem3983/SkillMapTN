"""Page Streamlit du module Machine Learning (Membre 3).

Lancer :  python -m streamlit run app/ml_classification.py
(le fichier peut ensuite etre deplace dans app/pages/ par la personne qui assemble l'application)
"""
import base64
import io
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # racine du depot -> import src.*

import pandas as pd
import streamlit as st

from src.machine_learning.classifier import ModelNotFoundError, _scores, classify_jobs, load_model
from src.machine_learning.config import CATEGORIES, REPORT_DIR, ROOT
from src.machine_learning.train import make_text

LOW_CONFIDENCE = 0.40     # seuil d'avertissement (score relatif, non calibre)
CLASSIFIED_FILE = ROOT / "data" / "processed" / "classified_jobs.csv"

EXAMPLES = {
    "(saisie libre)": ("", ""),
    "Exemple : Data & BI": (
        "Tableau de bord Power BI pour le suivi des ventes",
        "Collecter et nettoyer des donnees issues de plusieurs sources, modeliser un entrepot de donnees, "
        "creer des tableaux de bord Power BI et des indicateurs KPI pour la direction commerciale."),
    "Exemple : Systems & Networks": (
        "Migration d'un reseau WAN vers SD-WAN",
        "Auditer l'existant, concevoir et deployer une architecture SD-WAN, configurer les routeurs, les VLAN, "
        "la supervision reseau et la haute disponibilite des liens MPLS et Internet."),
    "Exemple : Non-IT": (
        "Strategie de marketing digital",
        "Elaborer un plan de communication, animer les reseaux sociaux, analyser la concurrence et "
        "mesurer l'acquisition de clients."),
}

st.set_page_config(page_title="SkillMap TN - Classification", layout="wide")
st.title("Classification des annonces de PFE")
st.caption("Module Machine Learning : chaque annonce est classee dans l'une des 6 categories de SkillMap TN.")


# ------------------------------------------------------------------ utilitaires
@st.cache_data
def read_csv(name, mtime):
    """mtime sert de cle de cache : si le fichier change, la page relit le nouveau."""
    p = REPORT_DIR / name
    return pd.read_csv(p, encoding="utf-8-sig") if p.exists() else None


def read_json(name):
    p = REPORT_DIR / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def mtime(name):
    p = REPORT_DIR / name
    return p.stat().st_mtime if p.exists() else 0


def csv(name):
    return read_csv(name, mtime(name))


def when(name):
    t = mtime(name)
    return datetime.fromtimestamp(t).strftime("%d/%m/%Y %H:%M") if t else "absent"


def show_png(name, title, command):
    """Affiche une image ; si elle manque, dit clairement laquelle et quelle commande la recree."""
    p = REPORT_DIR / name
    st.markdown(f"**{title}**")
    if not p.exists():
        st.warning(f"Image absente : `{name}`. Pour la creer, lancer dans un terminal : `{command}`")
        return
    data = p.read_bytes()
    if len(data) < 1000 or not data.startswith(b"\x89PNG\r\n\x1a\n"):
        st.error(f"Le fichier `{name}` est vide ou corrompu ({len(data)} octets). "
                 f"Le recreer avec : `{command}`")
        return
    # Image integree directement dans la page (base64) : ne depend pas du serveur de medias de Streamlit
    b64 = base64.b64encode(data).decode("ascii")
    st.markdown(f'<img src="data:image/png;base64,{b64}" style="max-width:100%;height:auto;" alt="{title}">',
                unsafe_allow_html=True)
    st.caption(f"{name} - genere le {when(name)} ({len(data) // 1024} Ko)")


def show_text(name, command):
    p = REPORT_DIR / name
    if p.exists():
        st.code(p.read_text(encoding="utf-8"))
    else:
        st.warning(f"Fichier absent : `{name}`. Pour le creer : `{command}`")


try:
    _, meta = load_model()
except ModelNotFoundError:
    st.error("Modele introuvable. Lancer dans un terminal : "
             "`python -m src.machine_learning.train --model linear_svm --with-test`")
    st.stop()

pipe, _ = load_model()

# ------------------------------------------------------------------ barre laterale
with st.sidebar:
    st.header("Etat du module")
    st.write(f"**Modele deploye :** {meta.get('model', '?')}")
    st.write(f"**Annonces d'entrainement :** {meta.get('n_samples', '?')}")
    st.write(f"**Entraine le :** {str(meta.get('trained_at', '?'))[:10]}")
    st.write("**Jeu de test inclus :** " + ("oui" if meta.get("includes_test_set") else "non"))
    st.divider()
    st.subheader("Rapports d'evaluation")
    for f in ["holdout_summary.json", "evaluation_summary.json", "holdout_confusion.png",
              "confusion_matrix_oof.png", "learning_curve.png", "top_terms.csv"]:
        st.caption(("OK  " if mtime(f) else "ABSENT  ") + f + (f"  ({when(f)})" if mtime(f) else ""))
    if st.button("Recharger les rapports"):
        st.cache_data.clear()
        st.rerun()

# ------------------------------------------------------------------ bandeau
c1, c2, c3, c4 = st.columns(4)
c1.metric("Modele deploye", meta.get("model", "?"))
c2.metric("Annonces d'entrainement", meta.get("n_samples", "?"))
c3.metric("Entraine le", str(meta.get("trained_at", "?"))[:10])
c4.metric("Categories", len(CATEGORIES))

with st.expander("Pourquoi on ne voit que le modele « " + str(meta.get("model", "?")) + " » ?"):
    st.markdown(
        "On a **compare 3 modeles** (Naive Bayes, Regression logistique, SVM lineaire) et une baseline. "
        "Un seul est ensuite **deploye** : c'est celui que l'agent utilise pour classer. "
        "Ici c'est le SVM lineaire, choisi avec `--model linear_svm` car il est le plus stable en "
        "validation croisee.\n\n"
        "- Le bandeau ci-dessus indique le modele **deploye**.\n"
        "- L'onglet **Evaluation** montre la comparaison de **tous** les modeles.\n"
        "- Pour changer de modele : `python -m src.machine_learning.train --model "
        "{naive_bayes|logistic_regression|linear_svm} --with-test`.")
untrained = meta.get("untrained_classes", {})
if untrained:
    st.caption("Classes non apprises (trop peu d'exemples) : "
               + ", ".join(f"{k} ({v})" for k, v in untrained.items()) + ". Le modele ne les predit jamais.")

tab_pred, tab_file, tab_eval, tab_corpus, tab_data = st.tabs(
    ["Classer une annonce", "Classer un fichier CSV", "Evaluation", "Corpus classe", "Donnees et erreurs"])

# ---------------------------------------------------------------- 1. une annonce
with tab_pred:
    choice = st.selectbox("Charger un exemple", list(EXAMPLES))
    ex_title, ex_desc = EXAMPLES[choice]
    title = st.text_input("Titre de l'annonce", value=ex_title, key=f"t_{choice}")
    description = st.text_area("Description", value=ex_desc, height=200, key=f"d_{choice}")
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
            sc = _scores(pipe, make_text(pd.DataFrame({"title": [title], "description": [description]})))[0]
            st.markdown("**Score de chaque categorie**")
            st.bar_chart(pd.Series(sc, index=[str(c) for c in pipe.classes_], name="score").sort_values())
            st.caption("Le score n'est pas une probabilite calibree : il sert a comparer des categories "
                       "ou des annonces entre elles. Un score proche entre deux categories = annonce ambigue.")

# ---------------------------------------------------------------- 2. fichier CSV
with tab_file:
    st.write("Envoyez un fichier CSV avec les colonnes **title** et **description** "
             "(**job_id** facultatif). Chaque ligne sera classee.")
    up = st.file_uploader("Fichier CSV", type="csv")
    if up is not None:
        try:
            raw = pd.read_csv(up, encoding="utf-8-sig", dtype=str).fillna("")
        except Exception as exc:                                    # fichier illisible
            st.error(f"Lecture impossible : {exc}")
            raw = None
        if raw is not None:
            missing = [c for c in ("title", "description") if c not in raw.columns]
            if missing:
                st.error(f"Colonne(s) manquante(s) : {', '.join(missing)}")
            elif len(raw) > 5000:
                st.error("Fichier trop grand pour cette page (5000 lignes max).")
            else:
                if "job_id" not in raw.columns:
                    raw.insert(0, "job_id", [str(i + 1) for i in range(len(raw))])
                has_text = (raw["title"].str.strip() != "") | (raw["description"].str.strip() != "")
                ok = raw[has_text]
                if len(ok) < len(raw):
                    st.warning(f"{len(raw) - len(ok)} ligne(s) sans texte ignoree(s).")
                out = pd.DataFrame(classify_jobs(ok[["job_id", "title", "description"]].to_dict("records")))
                res = ok.reset_index(drop=True).merge(out, on="job_id", how="left", suffixes=("", "_ml"))
                res["a_verifier"] = res["confidence"] < LOW_CONFIDENCE
                st.success(f"{len(res)} annonces classees, dont {int(res['a_verifier'].sum())} "
                           f"a verifier (score < {LOW_CONFIDENCE}).")
                st.bar_chart(res["category"].value_counts())
                st.dataframe(res[["job_id", "title", "category", "confidence", "a_verifier"]], hide_index=True)
                buf = io.StringIO()
                res.to_csv(buf, index=False)
                st.download_button("Telecharger le resultat (CSV)", buf.getvalue().encode("utf-8-sig"),
                                   file_name="annonces_classees.csv", mime="text/csv")

# ---------------------------------------------------------------- 3. evaluation
with tab_eval:
    with st.expander("Comment lire cette page ?"):
        st.markdown(
            "- **Macro F1** : note globale sur 1, qui compte toutes les categories a egalite (meme les rares).\n"
            "- **Accuracy** : pourcentage d'annonces bien classees.\n"
            "- **IC 95 %** : fourchette probable de la vraie performance. Large = mesure peu precise.\n"
            "- **Matrice de confusion** : lignes = vraie categorie, colonnes = categorie predite. "
            "Une diagonale foncee = peu d'erreurs ; une case hors diagonale = confusion entre deux categories.\n"
            "- **Jeu de test** : annonces jamais vues pendant l'entrainement = mesure la plus honnete.")
    hold = read_json("holdout_summary.json")
    if hold:
        lo_h, hi_h = hold["bootstrap_ci95_macro_f1"]
        st.subheader("Resultat principal : jeu de test mis de cote")
        a, b, c = st.columns(3)
        a.metric("Macro F1", f"{hold['test_macro_f1']:.3f}")
        b.metric("Accuracy", f"{hold['test_accuracy']:.3f}")
        c.metric("IC 95 % (bootstrap)", f"[{lo_h:.2f} ; {hi_h:.2f}]")
        st.caption(f"{hold['n_test']} annonces jamais vues ({hold['n_train']} pour l'entrainement). "
                   f"Modele retenu par validation croisee sur le train : {hold['chosen_model']}. "
                   f"Rapport genere le {when('holdout_summary.json')}.")
        hc = csv("holdout_comparison.csv")
        if hc is not None:
            st.markdown("**Comparaison des modeles sur le jeu de test**")
            st.dataframe(hc.round(3), hide_index=True)
            if "macro_f1" in hc.columns:
                st.bar_chart(hc.set_index("model")["macro_f1"])
        left, right = st.columns(2)
        with left:
            show_png("holdout_confusion.png", "Matrice de confusion (jeu de test)",
                     "python -m src.machine_learning.evaluate_holdout")
        with right:
            st.markdown("**Rapport par categorie (jeu de test)**")
            show_text("holdout_report.txt", "python -m src.machine_learning.evaluate_holdout")
        he = csv("holdout_errors.csv")
        if he is not None:
            with st.expander(f"Erreurs sur le test ({len(he)})"):
                st.dataframe(he, hide_index=True)
        st.divider()
    else:
        st.info("Pas encore de rapport sur le jeu de test. Lancer : "
                "`python -m src.machine_learning.evaluate_holdout`")

    summ = read_json("evaluation_summary.json")
    if summ is None:
        st.info("Pas de rapport de validation croisee. Lancer : `python -m src.machine_learning.evaluate`")
    else:
        lo, hi = summ["bootstrap_ci95"]
        st.subheader("Validation croisee (predictions out-of-fold)")
        a, b = st.columns(2)
        a.metric("Macro F1", f"{summ['oof_macro_f1']:.3f}")
        b.metric("IC 95 % (bootstrap)", f"[{lo:.2f} ; {hi:.2f}]")
        st.caption(f"{summ['n_samples']} annonces, {summ['cv_splits']} plis. "
                   f"Rapport genere le {when('evaluation_summary.json')}.")
        comp = csv("model_comparison.csv")
        if comp is not None:
            st.markdown("**Comparaison des modeles (CV repetee, avec baseline)**")
            st.dataframe(comp.round(3), hide_index=True)
            if "macro_f1_mean" in comp.columns:
                st.bar_chart(comp.set_index("model")["macro_f1_mean"])
        left, right = st.columns(2)
        with left:
            show_png("confusion_matrix_oof.png", "Matrice de confusion (validation croisee)",
                     "python -m src.machine_learning.evaluate")
        with right:
            st.markdown("**Rapport par categorie**")
            show_text("classification_report_oof.txt", "python -m src.machine_learning.evaluate")
        show_png("learning_curve.png", "Courbe d'apprentissage : plus d'annonces = meilleur score ?",
                 "python -m src.machine_learning.evaluate")

# ---------------------------------------------------------------- 4. corpus classe
with tab_corpus:
    if not CLASSIFIED_FILE.exists():
        st.info("Corpus pas encore classe. Lancer : `python -m src.machine_learning.predict_corpus`")
    else:
        cj = pd.read_csv(CLASSIFIED_FILE, encoding="utf-8-sig")
        st.write(f"**{len(cj)} annonces classees** (fichier genere le "
                 f"{datetime.fromtimestamp(CLASSIFIED_FILE.stat().st_mtime):%d/%m/%Y %H:%M}).")
        a, b = st.columns(2)
        a.metric("Score moyen", f"{cj['confidence'].mean():.2f}")
        b.metric(f"Annonces sous {LOW_CONFIDENCE}", int((cj["confidence"] < LOW_CONFIDENCE).sum()))
        st.markdown("**Repartition des categories predites**")
        st.bar_chart(cj["predicted_category"].value_counts())
        st.caption("Attention : ce sont des predictions, pas des vraies categories. "
                   "Les annonces deja etiquetees ont servi a l'entrainement.")
        cat = st.selectbox("Voir les annonces d'une categorie", ["(toutes)"] + sorted(cj["predicted_category"].unique()))
        only_low = st.checkbox(f"Seulement les annonces peu sures (score < {LOW_CONFIDENCE})")
        view = cj if cat == "(toutes)" else cj[cj["predicted_category"] == cat]
        if only_low:
            view = view[view["confidence"] < LOW_CONFIDENCE]
        st.dataframe(view[["job_id", "title", "predicted_category", "confidence"]]
                     .sort_values("confidence").head(300), hide_index=True)
        st.caption(f"{len(view)} annonces ; les 300 moins sures sont affichees.")

# ---------------------------------------------------------------- 5. donnees / erreurs
with tab_data:
    summ = read_json("evaluation_summary.json")
    if summ:
        st.subheader("Distribution des classes etiquetees")
        st.bar_chart(pd.Series(summ["class_counts"], name="annonces"))
        st.caption("Desequilibre marque : c'est pourquoi la metrique principale est le Macro F1.")
    err = csv("errors_oof.csv")
    if err is not None:
        st.subheader(f"Erreurs de la validation croisee ({len(err)})")
        st.dataframe(err, hide_index=True)
    terms = csv("top_terms.csv")
    if terms is not None:
        st.subheader("Termes les plus influents par categorie")
        cat = st.selectbox("Categorie", sorted(terms["category"].unique()), key="terms_cat")
        st.write(", ".join(terms.loc[terms["category"] == cat, "term"]))
    if not summ and err is None and terms is None:
        st.info("Aucun rapport. Lancer : `python -m src.machine_learning.evaluate`")