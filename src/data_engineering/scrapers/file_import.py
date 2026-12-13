"""Import d'un fichier CSV ou JSON (dont l'ancien pfebooks_stages.csv)."""
import csv
import hashlib
import json
from pathlib import Path

from src.data_engineering.scrapers.base import Item, Source

# nom standard -> noms de colonnes acceptes (le premier non vide gagne)
ALIASES = {
    "title": ("title", "titre"),
    "company": ("company", "entreprise"),
    "description": ("description",),
    "city": ("city", "ville"),
    "country": ("country", "pays"),
    "location": ("location", "lieu_liste"),
    "posted_date": ("posted_date", "date_publication"),
    "date_precision": ("date_precision",),
    "url": ("url", "source_url"),
    "offer_type": ("offer_type",),
    "job_types": ("job_types",),
    "stage_location": ("stage_location", "lieu_stage"),
    "first_seen": ("first_seen", "date_scraping"),
}
SOURCE_NAMES = {"pfebooks.com": "pfebooks"}


def map_row(row):
    out = {}
    for std, names in ALIASES.items():
        out[std] = next((str(row[n]) for n in names if row.get(n) not in (None, "")), "")
    return out


def read_rows(path):
    path = Path(path)
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(data, list):
            raise ValueError("Le JSON doit contenir une liste d'annonces.")
        return data
    if path.suffix.lower() == ".csv":
        with open(path, newline="", encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))
    raise ValueError("Format accepte : .csv ou .json")


class FileSource(Source):
    def __init__(self, path, default_source="fichier"):
        super().__init__()
        self.path = Path(path)
        self.name = "import_fichier"
        self.default_source = default_source

    def fetch(self, known_keys):
        for number, row in enumerate(read_rows(self.path), 1):
            if not isinstance(row, dict):
                yield Item("rejet", key=f"ligne {number}", raw={"valeur": str(row)[:200]},
                           message="ligne qui n'est pas un objet")
                continue
            raw = map_row(row)
            origin = str(row.get("source") or self.default_source)
            raw["source"] = SOURCE_NAMES.get(origin, origin)
            key = raw["url"] or "hash:" + hashlib.sha1(
                "|".join(raw[k] for k in ("title", "company", "location", "description")).encode()).hexdigest()
            yield Item("annonce", key=key, raw=raw)
