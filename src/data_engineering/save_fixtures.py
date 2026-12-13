"""Sauvegarde deux vraies pages pour les tests du parser (tests/fixtures/, ignore par Git).
Lancer : python -m src.data_engineering.save_fixtures"""
import time
from pathlib import Path
from urllib.parse import urlparse

import requests
from dotenv import load_dotenv

from src.data_engineering.scrapers.pfebooks import MIN_DELAY, build_robots, request_with_retries, user_agent

URLS = [
    "https://pfebooks.com/stages/er-ros-robot-educatif-autonome-ros2-elite-robotique-mahdia/",
    "https://pfebooks.com/catalogue/2026/pfe-book-sim3d-2026-2027/",
]

if __name__ == "__main__":
    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    agent = user_agent()
    FIXTURES = Path(__file__).resolve().parents[2] / "tests" / "fixtures"
    FIXTURES.mkdir(parents=True, exist_ok=True)
    rp = build_robots()
    session = requests.Session()
    session.headers.update({"User-Agent": agent})
    for url in URLS:
        if not rp.can_fetch(agent, url):
            print("robots.txt interdit :", url)
            continue
        time.sleep(MIN_DELAY)
        html = request_with_retries(session, "GET", url).text
        name = urlparse(url).path.strip("/").replace("/", "_") + ".html"
        with open(FIXTURES / name, "w", encoding="utf-8") as f:
            f.write(html)
        print("saved", name, len(html), "caractères")
