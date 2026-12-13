"""Orchestration : source -> brut -> nettoyage -> validation -> deduplication -> SQLite.

Utilisation :
    python -m src.data_engineering.monitor collect
    python -m src.data_engineering.monitor collect --limit 5 --pages 1
    python -m src.data_engineering.monitor import chemin/pfebooks_stages.csv
    python -m src.data_engineering.monitor export data/raw/annonces.csv
    python -m src.data_engineering.monitor export-cleaned          # -> data/processed/cleaned_jobs.csv
    python -m src.data_engineering.monitor stats
"""
import argparse
import json
import logging
import sqlite3
from contextlib import contextmanager
from pathlib import Path

from src.data_engineering.cleaner import clean, mask_raw
from src.data_engineering.database import COUNTERS, Database
from src.data_engineering.validator import validate

ROOT = Path(__file__).resolve().parents[2]            # racine du depot
CONFIG_FILE = Path(__file__).resolve().parent / "config" / "sources.json"
DATA_DIR = ROOT / "data" / "raw"                       # ignore par Git (voir .gitignore)
DB_FILE = DATA_DIR / "skillmap.db"
log = logging.getLogger("pipeline")


class AlreadyRunning(RuntimeError):
    pass


def setup_logging():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not log.handlers:
        fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
        for handler in (logging.StreamHandler(), logging.FileHandler(DATA_DIR / "pipeline.log", encoding="utf-8")):
            handler.setFormatter(fmt)
            log.addHandler(handler)
        log.setLevel(logging.INFO)


def load_config(path=CONFIG_FILE):
    return json.loads(Path(path).read_text(encoding="utf-8"))


@contextmanager
def run_lock(db_path):
    """Une seule collecte a la fois (Windows/Linux). Libere automatiquement si le programme plante."""
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    lock = sqlite3.connect(str(db_path) + ".lock", timeout=0, isolation_level=None)
    try:
        try:
            lock.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as e:
            raise AlreadyRunning("Une collecte est deja en cours.") from e
        yield
    finally:
        lock.close()


def process_item(db, run_id, source_name, item):
    """Traite UNE annonce dans UNE transaction. Retourne le nom du compteur."""
    with db.con:
        if item.kind == "vu":
            db.touch(source_name, item.key)
            return "seen"
        if item.kind == "attente":
            return "pending"
        raw = mask_raw(item.raw)
        origin = raw.get("source") or source_name
        raw_id = db.add_raw(run_id, origin, item.key, raw)
        if item.kind == "rejet":
            db.add_reject(run_id, item.key, raw.get("titre") or raw.get("title", ""), [item.message], raw_id)
            return "rejected"
        ad = clean({**raw, "source": origin})
        reasons = validate(ad)
        if reasons:
            db.add_reject(run_id, item.key, ad["title"], reasons, raw_id)
            return "rejected"
        return db.upsert(origin, item.key, ad, raw_id)


def run_pipeline(source, db_path=DB_FILE):
    with run_lock(db_path):
        db = Database(db_path)
        counts = dict.fromkeys(COUNTERS, 0)
        run_id = db.start_run(source.name)
        status, message = "echec", ""
        try:
            for item in source.fetch(db.known_keys(source.name)):
                counts["received"] += 1
                if item.kind == "erreur":
                    counts["failed"] += 1
                    db.add_error(run_id, source.name, "detail", item.key, item.message)
                    continue
                try:
                    counts[process_item(db, run_id, source.name, item)] += 1
                except Exception as e:              # noqa: BLE001 - une annonce n'arrete pas la collecte
                    counts["failed"] += 1
                    log.exception("Echec de traitement : %s", item.key)
                    db.add_error(run_id, source.name, "traitement", item.key, f"{type(e).__name__}: {e}")
            for error in source.connection_errors:
                counts["connection_errors"] += 1
                db.add_error(run_id, source.name, "connexion", "", error)
                message = error
            if source.listing_complete and not source.connection_errors:
                gone = db.deactivate_missing(source.name, source.listed_keys)
                if gone is None:
                    message = "Plus de 50 % des annonces absentes : desactivation annulee, a verifier."
                    db.add_error(run_id, source.name, "desactivation", "", message)
                else:
                    counts["deactivated"] = gone
            if source.connection_errors and counts["received"] == 0:
                status = "echec"
            elif counts["connection_errors"] or counts["failed"]:
                status = "partiel"
            else:
                status = "succes"
        except KeyboardInterrupt:
            status = "interrompue"
            raise
        except Exception as e:                      # noqa: BLE001
            message = f"{type(e).__name__}: {e}"
            counts["connection_errors"] += 1
            log.exception("Collecte en echec")
            db.add_error(run_id, source.name, "collecte", "", message)
        finally:
            db.finish_run(run_id, source.name, status, counts, message)
            db.close()
    result = {"run_id": run_id, "status": status, "message": message, **counts}
    log.info("Collecte %s : %s", source.name, result)
    return result


def build_pfebooks(config, limit=None, pages=None, refresh=False):
    from src.data_engineering.scrapers.pfebooks import PFEBooksSource
    cfg = config["pfebooks"]
    auth = cfg.get("authorization", {})
    if not cfg.get("enabled") or not auth.get("confirmed"):
        raise RuntimeError("Source desactivee ou autorisation non confirmee dans config/sources.json")
    return PFEBooksSource(delay=cfg.get("delay_seconds", 3),
                          detail_limit=cfg.get("detail_limit", 20) if limit is None else limit,
                          max_pages=pages or cfg.get("max_pages"), refresh=refresh)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Pipeline SKILLMAP TN")
    sub = ap.add_subparsers(dest="command", required=True)
    c = sub.add_parser("collect", help="collecter depuis PFEBooks")
    c.add_argument("--limit", type=int, help="nombre max de pages de detail (0 = sans limite)")
    c.add_argument("--pages", type=int, help="nombre max de pages de liste")
    c.add_argument("--refresh", action="store_true", help="re-telecharger les details deja connus")
    sub.add_parser("import", help="importer un CSV/JSON").add_argument("path")
    sub.add_parser("export", help="exporter en CSV/JSON").add_argument("path")
    ec = sub.add_parser("export-cleaned", help="ecrire data/processed/cleaned_jobs.csv (contrat du projet)")
    ec.add_argument("path", nargs="?", help="fichier de sortie (defaut : data/processed/cleaned_jobs.csv)")
    ec.add_argument("--it-only", action="store_true", help="annonces marquees is_it seulement (heuristique)")
    ec.add_argument("--active-only", action="store_true", help="annonces encore en ligne seulement")
    sub.add_parser("stats", help="afficher les totaux")
    args = ap.parse_args(argv)

    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
    setup_logging()

    if args.command == "collect":
        result = run_pipeline(build_pfebooks(load_config(), args.limit, args.pages, args.refresh))
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["status"] == "succes" else 1
    if args.command == "import":
        from src.data_engineering.scrapers.file_import import FileSource
        result = run_pipeline(FileSource(args.path))
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["status"] == "succes" else 1
    if args.command == "export-cleaned":
        from src.data_engineering.collector import PROCESSED_FILE, export_cleaned_jobs
        target = args.path or PROCESSED_FILE
        count = export_cleaned_jobs(target, only_it=args.it_only, active_only=args.active_only)
        print(f"{count} annonces exportees vers {target}")
        return 0
    db = Database(DB_FILE)
    try:
        if args.command == "export":
            print(f"{db.export(args.path)} annonces exportees vers {args.path}")
        else:
            print(json.dumps(db.totals(), ensure_ascii=False, indent=2))
    finally:
        db.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
