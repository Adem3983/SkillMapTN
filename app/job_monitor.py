"""Job Monitor (Module 1 - Data Engineering). Lancer depuis la racine : streamlit run app/job_monitor.py"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # racine du depot -> import src.*

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.data_engineering.scrapers.file_import import FileSource
from src.data_engineering.database import Database
from src.data_engineering.monitor import (DB_FILE, ROOT, AlreadyRunning, build_pfebooks, load_config, run_pipeline,
                              setup_logging)

load_dotenv(ROOT / ".env")
setup_logging()

st.set_page_config(page_title="SKILLMAP TN - Job Monitor", layout="wide")
st.title("Job Monitor")


def launch(source):
    try:
        with st.spinner("Traitement en cours, gardez cette page ouverte..."):
            st.session_state["result"] = run_pipeline(source)
        st.rerun()
    except AlreadyRunning as e:
        st.warning(str(e))
    except (RuntimeError, ValueError, OSError) as e:
        st.error(str(e))


with st.sidebar:
    st.header("Collecte manuelle")
    limit = st.number_input("Nombre max de pages de détail", min_value=1, max_value=200, value=5)
    st.caption("La liste est parcourue avec un délai entre les requêtes : cela peut prendre plusieurs minutes.")
    if st.button("Lancer une collecte"):
        try:
            source = build_pfebooks(load_config(), limit=int(limit))
        except (RuntimeError, ValueError, OSError, KeyError) as e:
            st.error(str(e))
        else:
            launch(source)

    st.header("Import CSV / JSON")
    uploaded = st.file_uploader("Fichier autorisé", type=["csv", "json"])
    if uploaded is not None and st.button("Importer"):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / f"import{Path(uploaded.name).suffix.lower()}"
            path.write_bytes(uploaded.getvalue())
            launch(FileSource(path))

result = st.session_state.get("result")
if result:
    show = st.success if result["status"] == "succes" else st.warning
    show(f"Collecte n°{result['run_id']} : {result['status']}. {result['message']}")

db = Database(DB_FILE)
totals = db.totals()
last = totals["last_run"] or {}

st.subheader("Base de données")
a, b, c, d = st.columns(4)
a.metric("Annonces stockées", totals["stored"])
b.metric("Annonces uniques", totals["unique"])
c.metric("Doublons exacts", totals["exact_duplicates"])
d.metric("Quasi-doublons à vérifier", totals["near_duplicates"])

st.subheader("Dernière collecte")
st.write(f"**Début :** {last.get('started_at', 'aucune')} | **Statut :** {last.get('status', '-')}")
a, b, c, d = st.columns(4)
a.metric("Nouvelles", last.get("new", 0))
b.metric("Doublons détectés", last.get("duplicates", 0))
c.metric("Rejetées", last.get("rejected", 0))
d.metric("Erreurs", last.get("failed", 0) + last.get("connection_errors", 0))
a, b, c, d = st.columns(4)
a.metric("Reçues", last.get("received", 0))
b.metric("Mises à jour", last.get("updated", 0))
c.metric("Déjà vues", last.get("seen", 0))
d.metric("En attente de détail", last.get("pending", 0))


def table(title, sql):
    st.subheader(title)
    rows = db.query(sql)
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True)
    else:
        st.info("Aucune donnée.")


table("État des sources", "SELECT * FROM sources ORDER BY name")
table("Historique des collectes", "SELECT * FROM runs ORDER BY id DESC LIMIT 100")
table("Raisons de rejet (dernière collecte)",
      "SELECT reasons, COUNT(*) AS nombre FROM rejects WHERE run_id=(SELECT MAX(id) FROM runs) "
      "GROUP BY reasons ORDER BY nombre DESC")
table("Dernières erreurs", "SELECT at, source, stage, source_key, message FROM errors ORDER BY id DESC LIMIT 50")
table("Dernières annonces",
      "SELECT job_id, title, company, city, posted_date, offer_type, is_it, duplicate_of, near_duplicate_of, url "
      "FROM jobs ORDER BY job_id DESC LIMIT 200")

st.subheader("Export (sans les doublons exacts)")
with tempfile.TemporaryDirectory() as folder:
    for fmt in ("csv", "json"):
        path = Path(folder) / f"annonces.{fmt}"
        db.export(path)
        st.download_button(f"Télécharger {fmt.upper()}", path.read_bytes(), file_name=path.name)
db.close()
