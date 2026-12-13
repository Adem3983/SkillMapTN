"""Source pfebooks.com : liste -> filtre Tunisie -> detail, une annonce a la fois.

A utiliser uniquement dans les limites de l'autorisation obtenue.
"""
import logging
import os
import time
from urllib import robotparser

import requests
from bs4 import BeautifulSoup

from src.data_engineering.scrapers.base import Item, Source
from src.data_engineering.scrapers.pfebooks_parser import parse_offer

log = logging.getLogger("pipeline")

BASE = "https://pfebooks.com"
LIST_URL = f"{BASE}/jm-ajax/get_listings/"
VERSION = "5.0"
PER_PAGE = 20
RETRIES = 3
MIN_DELAY = 3
TUNISIA_HINTS = ("tunisi", "tunis")


def user_agent():
    contact = os.getenv("SCRAPER_CONTACT", "").strip()
    if not contact:
        raise RuntimeError("Definis SCRAPER_CONTACT dans le fichier .env")
    return f"ProjetEtudiant-Scraper/{VERSION} (contact: {contact})"


def build_robots(session=None):
    """Lit robots.txt avec le MEME User-Agent que le scraper.

    RobotFileParser.read() s'identifie comme "Python-urllib" : certains serveurs repondent alors 403, que
    urllib interprete comme "tout est interdit". Regles standard appliquees ici :
    200 -> on applique les regles ; 4xx (fichier absent ou refuse) -> tout est permis ;
    5xx / erreur reseau -> tout est interdit par prudence (on n'insiste pas sur un site en panne).
    """
    rp = robotparser.RobotFileParser()
    rp.set_url(f"{BASE}/robots.txt")
    if session is None:
        session = requests.Session()
        session.headers.update({"User-Agent": user_agent()})
    try:
        r = session.get(f"{BASE}/robots.txt", timeout=30)
    except requests.RequestException:
        rp.disallow_all = True
        return rp
    if r.status_code == 200:
        rp.parse(r.text.splitlines())
    elif r.status_code >= 500:
        rp.disallow_all = True
    else:
        rp.allow_all = True
    return rp


def request_with_retries(session, method, url, delay=MIN_DELAY, **kw):
    """Reessaie seulement les erreurs temporaires (reseau, 429, 5xx)."""
    last = None
    for attempt in range(1, RETRIES + 1):
        try:
            r = session.request(method, url, timeout=30, **kw)
        except (requests.ConnectionError, requests.Timeout) as e:
            last, wait = e, delay * attempt
        else:
            if r.status_code != 429 and r.status_code < 500:
                r.raise_for_status()                  # 403, 404... : inutile d'insister
                return r
            retry_after = r.headers.get("Retry-After", "")
            wait = int(retry_after) if retry_after.isdigit() else delay * attempt * 3
            last = requests.HTTPError(f"HTTP {r.status_code}")
        log.warning("%s : %s (essai %s/%s)", url, last, attempt, RETRIES)
        if attempt < RETRIES:
            time.sleep(min(wait, 300))
    raise last


def parse_listings(html):
    soup = BeautifulSoup(html, "html.parser")
    rows = []
    for li in soup.select("li.job_listing"):
        def txt(sel):
            el = li.select_one(sel)
            return el.get_text(" ", strip=True) if el else ""
        a = li.find("a", href=True)
        rows.append({"titre": txt("h3"), "entreprise": txt(".company strong") or txt(".company"),
                     "lieu_liste": txt(".location"), "url": a["href"] if a else ""})
    return rows


class PFEBooksSource(Source):
    name = "pfebooks"

    def __init__(self, delay=MIN_DELAY, detail_limit=20, max_pages=None, refresh=False,
                 session=None, robots=None):
        super().__init__()
        self.delay = max(MIN_DELAY, delay)
        self.detail_limit = detail_limit          # None ou 0 = pas de limite
        self.max_pages = max_pages                # None = toute la liste
        self.refresh = refresh
        self.session, self.robots = session, robots

    def _setup(self):
        if self.session is None:
            self.session = requests.Session()
            self.session.headers.update({"User-Agent": user_agent(), "X-Requested-With": "XMLHttpRequest"})
        if self.robots is None:
            self.robots = build_robots()
        self.agent = self.session.headers.get("User-Agent", "*")
        crawl = self.robots.crawl_delay(self.agent) or self.robots.crawl_delay("*") or 0
        self.delay = max(self.delay, crawl)

    def fetch(self, known_keys):
        self._setup()
        if not self.robots.can_fetch(self.agent, LIST_URL):
            self.connection_errors.append("robots.txt interdit la liste des offres")
            return
        details = 0
        page, hard_stop = 1, self.max_pages or 500
        while page <= hard_stop:
            try:
                time.sleep(self.delay)
                payload = request_with_retries(
                    self.session, "POST", LIST_URL, delay=self.delay,
                    data={"search_keywords": "", "search_location": "", "per_page": PER_PAGE,
                          "orderby": "date", "order": "DESC", "page": page, "show_pagination": "false"}).json()
                listings = parse_listings(payload.get("html", ""))
                total_pages = int(payload["max_num_pages"])
            except Exception as e:                    # noqa: BLE001
                self.connection_errors.append(f"liste page {page} : {type(e).__name__}: {e}")
                return
            new = [x for x in listings if x["url"] and x["url"] not in self.listed_keys]
            if not new:
                # une page vide avant la fin annoncee = structure changee ou panne
                self.connection_errors.append(f"liste page {page} vide ou illisible")
                return
            for entry in new:
                url = entry["url"]
                self.listed_keys.add(url)
                if url in known_keys and not self.refresh:
                    yield Item("vu", key=url)
                    continue
                place = entry["lieu_liste"].lower()
                if not any(h in place for h in TUNISIA_HINTS):
                    yield Item("rejet", key=url, raw=entry, message="localisation hors Tunisie ou non precisee")
                    continue                          # aucun detail telecharge
                if self.detail_limit and details >= self.detail_limit:
                    yield Item("attente", key=url)
                    continue
                if not self.robots.can_fetch(self.agent, url):
                    yield Item("erreur", key=url, message="detail interdit par robots.txt")
                    continue
                details += 1
                yield self._detail(entry)
            if page >= total_pages:
                self.listing_complete = True
                return
            page += 1

    def _detail(self, entry):
        url = entry["url"]
        try:
            time.sleep(self.delay)
            html = request_with_retries(self.session, "GET", url, delay=self.delay).text
            o = parse_offer(html, url)               # section "Conditions" : liste blanche seulement
        except Exception as e:                        # noqa: BLE001 - une offre en echec n'arrete rien
            return Item("erreur", key=url, message=f"{type(e).__name__}: {e}")
        parts = [("Le sujet", o["texte_sujet"]), ("Missions", o["texte_missions"]),
                 ("Profil recherché", o["texte_profil"])]
        raw = {
            "source": self.name, "url": url,
            "title": o["titre"] or entry["titre"], "company": o["entreprise"] or entry["entreprise"],
            "description": "\n".join(f"{k} : {v}" for k, v in parts if v),
            "city": o["ville"], "country": o["pays"], "location": entry["lieu_liste"],
            "posted_date": o["date_publication"], "date_precision": "exact" if o["date_publication"] else "",
            "offer_type": "pfe", "job_types": "; ".join(o["job_types"]),
            "stage_location": o["lieu_stage"],
        }
        return Item("annonce", key=url, raw=raw)