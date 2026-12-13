"""Collectes periodiques. Lancer : python -m src.data_engineering.scheduler   (Ctrl+C pour arreter)

Le programme doit rester ouvert : si le PC s'eteint ou se met en veille, rien n'est collecte.
"""
import time

import schedule

from src.data_engineering.monitor import AlreadyRunning, ROOT, build_pfebooks, load_config, log, run_pipeline, setup_logging


def job():
    try:
        run_pipeline(build_pfebooks(load_config()))
    except AlreadyRunning as e:
        log.warning("%s Collecte planifiee ignoree.", e)
    except Exception:                                # noqa: BLE001 - le planificateur reste en vie
        log.exception("Collecte planifiee en echec")


def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    setup_logging()
    minutes = int(load_config()["pfebooks"].get("interval_minutes", 1440))
    if minutes < 30:
        raise SystemExit("interval_minutes doit etre >= 30")
    schedule.every(minutes).minutes.do(job)
    log.info("Planificateur actif : une collecte toutes les %s minutes (premiere dans %s minutes).",
             minutes, minutes)
    while True:
        schedule.run_pending()
        time.sleep(30)


if __name__ == "__main__":
    main()
