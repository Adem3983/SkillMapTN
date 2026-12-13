"""SQLite : schema, ecriture, statistiques et export."""
import csv
import json
import sqlite3
from datetime import datetime
from pathlib import Path

from src.data_engineering.deduplicator import content_hash, raw_hash, record_hash, title_company_key
from src.data_engineering.validator import looks_it

SCHEMA = """
CREATE TABLE IF NOT EXISTS sources(
  name TEXT PRIMARY KEY, last_run TEXT, last_success TEXT, status TEXT, message TEXT);
CREATE TABLE IF NOT EXISTS runs(
  id INTEGER PRIMARY KEY, source TEXT NOT NULL, started_at TEXT NOT NULL, ended_at TEXT, status TEXT NOT NULL,
  received INTEGER DEFAULT 0, new INTEGER DEFAULT 0, updated INTEGER DEFAULT 0, duplicates INTEGER DEFAULT 0,
  seen INTEGER DEFAULT 0, rejected INTEGER DEFAULT 0, failed INTEGER DEFAULT 0, pending INTEGER DEFAULT 0,
  connection_errors INTEGER DEFAULT 0, deactivated INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS raw_items(
  id INTEGER PRIMARY KEY, run_id INTEGER REFERENCES runs(id), source TEXT NOT NULL, source_key TEXT NOT NULL,
  payload TEXT NOT NULL, payload_hash TEXT NOT NULL, fetched_at TEXT NOT NULL,
  UNIQUE(source, source_key, payload_hash));
CREATE TABLE IF NOT EXISTS jobs(
  job_id INTEGER PRIMARY KEY, source TEXT NOT NULL, source_key TEXT NOT NULL, url TEXT, title TEXT NOT NULL,
  company TEXT, description TEXT NOT NULL, city TEXT, country TEXT, location TEXT, posted_date TEXT,
  date_precision TEXT, offer_type TEXT, job_types TEXT, stage_location TEXT, is_it INTEGER,
  content_hash TEXT NOT NULL, record_hash TEXT NOT NULL, tc_key TEXT,
  duplicate_of INTEGER REFERENCES jobs(job_id), near_duplicate_of INTEGER REFERENCES jobs(job_id),
  raw_id INTEGER REFERENCES raw_items(id), first_seen TEXT, last_seen TEXT, is_active INTEGER DEFAULT 1,
  UNIQUE(source, source_key));
CREATE INDEX IF NOT EXISTS ix_jobs_content ON jobs(content_hash);
CREATE INDEX IF NOT EXISTS ix_jobs_tc ON jobs(tc_key);
CREATE TABLE IF NOT EXISTS rejects(
  id INTEGER PRIMARY KEY, run_id INTEGER REFERENCES runs(id), source_key TEXT, title TEXT,
  reasons TEXT NOT NULL, raw_id INTEGER REFERENCES raw_items(id), at TEXT);
CREATE TABLE IF NOT EXISTS errors(
  id INTEGER PRIMARY KEY, run_id INTEGER REFERENCES runs(id), source TEXT, stage TEXT,
  source_key TEXT, message TEXT, at TEXT);
"""

COUNTERS = ("received", "new", "updated", "duplicates", "seen", "rejected", "failed", "pending",
            "connection_errors", "deactivated")
AD_COLUMNS = ("url", "title", "company", "description", "city", "country", "location", "posted_date",
              "date_precision", "offer_type", "job_types", "stage_location")


def now():
    return datetime.now().isoformat(timespec="seconds")


class Database:
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(str(path), timeout=30)
        self.con.row_factory = sqlite3.Row
        self.con.execute("PRAGMA journal_mode=WAL")
        self.con.execute("PRAGMA foreign_keys=ON")
        self.con.executescript(SCHEMA)

    def close(self):
        self.con.close()

    def query(self, sql, args=()):
        return [dict(r) for r in self.con.execute(sql, args)]

    # ---- collectes
    def start_run(self, source):
        with self.con:
            # appele sous verrou : une collecte restee "en_cours" a forcement ete interrompue
            self.con.execute("UPDATE runs SET status='interrompue' WHERE status='en_cours'")
            return self.con.execute("INSERT INTO runs(source, started_at, status) VALUES(?,?,'en_cours')",
                                    (source, now())).lastrowid

    def finish_run(self, run_id, source, status, counts, message=""):
        stamp = now()
        sets = ", ".join(f"{c}=?" for c in COUNTERS)
        with self.con:
            self.con.execute(f"UPDATE runs SET ended_at=?, status=?, {sets} WHERE id=?",
                             (stamp, status, *(counts[c] for c in COUNTERS), run_id))
            self.con.execute(
                "INSERT INTO sources(name,last_run,last_success,status,message) VALUES(?,?,?,?,?) "
                "ON CONFLICT(name) DO UPDATE SET last_run=excluded.last_run, status=excluded.status, "
                "message=excluded.message, last_success=COALESCE(excluded.last_success, sources.last_success)",
                (source, stamp, stamp if status == "succes" else None, status, message[:500]))

    # ---- tracabilite
    def add_raw(self, run_id, source, key, payload):
        digest = raw_hash(payload)
        self.con.execute(
            "INSERT OR IGNORE INTO raw_items(run_id,source,source_key,payload,payload_hash,fetched_at) "
            "VALUES(?,?,?,?,?,?)",
            (run_id, source, key, json.dumps(payload, ensure_ascii=False), digest, now()))
        return self.con.execute("SELECT id FROM raw_items WHERE source=? AND source_key=? AND payload_hash=?",
                                (source, key, digest)).fetchone()[0]

    def add_reject(self, run_id, key, title, reasons, raw_id):
        self.con.execute("INSERT INTO rejects(run_id,source_key,title,reasons,raw_id,at) VALUES(?,?,?,?,?,?)",
                         (run_id, key, title, "; ".join(reasons), raw_id, now()))

    def add_error(self, run_id, source, stage, key, message):
        with self.con:
            self.con.execute("INSERT INTO errors(run_id,source,stage,source_key,message,at) VALUES(?,?,?,?,?,?)",
                             (run_id, source, stage, key, message[:1000], now()))

    # ---- annonces
    def known_keys(self, source):
        return {r[0] for r in self.con.execute("SELECT source_key FROM jobs WHERE source=?", (source,))}

    def touch(self, source, key):
        self.con.execute("UPDATE jobs SET last_seen=?, is_active=1 WHERE source=? AND source_key=?",
                         (now(), source, key))

    def _first_with(self, column, value, exclude):
        if not value:
            return None
        row = self.con.execute(
            f"SELECT job_id FROM jobs WHERE {column}=? AND duplicate_of IS NULL AND job_id != ? "
            "ORDER BY job_id LIMIT 1", (value, exclude)).fetchone()
        return row[0] if row else None

    def _release_copies(self, job_id):
        """L'original change : ses copies exactes elisent un nouvel original."""
        copies = [r[0] for r in self.con.execute(
            "SELECT job_id FROM jobs WHERE duplicate_of=? ORDER BY job_id", (job_id,))]
        if copies:
            head = copies[0]
            self.con.execute("UPDATE jobs SET duplicate_of=NULL WHERE job_id=?", (head,))
            self.con.execute("UPDATE jobs SET duplicate_of=? WHERE duplicate_of=?", (head, job_id))

    def upsert(self, source, key, ad, raw_id):
        """Retourne 'new', 'updated', 'duplicates' ou 'seen'."""
        c_hash, r_hash, tc = content_hash(ad), record_hash(ad), title_company_key(ad)
        old = self.con.execute("SELECT job_id, record_hash, content_hash, duplicate_of FROM jobs "
                               "WHERE source=? AND source_key=?", (source, key)).fetchone()
        if old and old["record_hash"] == r_hash:
            self.touch(source, key)
            return "seen"
        job_id = old["job_id"] if old else -1
        if old and old["content_hash"] == c_hash:
            duplicate_of = old["duplicate_of"]
            near = None if duplicate_of else self._first_with("tc_key", tc, job_id)
            if near and near > job_id:
                near = None
        else:
            if old:
                self._release_copies(job_id)
            duplicate_of = self._first_with("content_hash", c_hash, job_id)
            near = None if duplicate_of else self._first_with("tc_key", tc, job_id)
        values = {k: ad[k] for k in AD_COLUMNS}
        values.update(is_it=looks_it(ad), content_hash=c_hash, record_hash=r_hash, tc_key=tc,
                      duplicate_of=duplicate_of, near_duplicate_of=near, raw_id=raw_id,
                      last_seen=now(), is_active=1)
        if old:
            sets = ", ".join(f"{k}=?" for k in values)
            self.con.execute(f"UPDATE jobs SET {sets} WHERE job_id=?", (*values.values(), job_id))
            return "updated"
        values.update(source=source, source_key=key, first_seen=ad.get("first_seen") or now())
        self.con.execute(f"INSERT INTO jobs({', '.join(values)}) VALUES({', '.join('?' * len(values))})",
                         tuple(values.values()))
        return "duplicates" if duplicate_of else "new"

    def deactivate_missing(self, source, listed):
        """Desactive les annonces absentes d'une liste COMPLETE.

        Securite : si plus de la moitie des annonces actives disparait, on ne touche a rien.
        """
        active = [r[0] for r in self.con.execute(
            "SELECT source_key FROM jobs WHERE source=? AND is_active=1", (source,))]
        missing = [k for k in active if k not in listed]
        if len(active) >= 10 and len(missing) > len(active) / 2:
            return None
        with self.con:
            self.con.executemany("UPDATE jobs SET is_active=0 WHERE source=? AND source_key=?",
                                 [(source, k) for k in missing])
        return len(missing)

    # ---- lecture
    def totals(self):
        one = lambda sql: self.con.execute(sql).fetchone()[0]    # noqa: E731
        last = self.query("SELECT * FROM runs ORDER BY id DESC LIMIT 1")
        return {"stored": one("SELECT COUNT(*) FROM jobs"),
                "unique": one("SELECT COUNT(*) FROM jobs WHERE duplicate_of IS NULL"),
                "exact_duplicates": one("SELECT COUNT(*) FROM jobs WHERE duplicate_of IS NOT NULL"),
                "near_duplicates": one("SELECT COUNT(*) FROM jobs WHERE near_duplicate_of IS NOT NULL"),
                "last_run": last[0] if last else None}

    def export(self, path):
        """Exporte les annonces SANS les doublons exacts, en CSV ou JSON selon l'extension."""
        rows = self.query(
            "SELECT job_id, source, url, title, company, description, city, country, location, posted_date, "
            "date_precision, offer_type, job_types, stage_location, is_it, near_duplicate_of, first_seen, "
            "last_seen, is_active FROM jobs WHERE duplicate_of IS NULL ORDER BY job_id")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix.lower() == ".json":
            path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        elif path.suffix.lower() == ".csv":
            columns = list(rows[0]) if rows else ["job_id"]
            with open(path, "w", newline="", encoding="utf-8-sig") as f:
                w = csv.DictWriter(f, fieldnames=columns)
                w.writeheader()
                # neutralise les formules a l'ouverture dans Excel
                w.writerows({k: ("'" + v if isinstance(v, str) and v[:1] in "=+-@" else v)
                             for k, v in r.items()} for r in rows)
        else:
            raise ValueError("Format d'export : .csv ou .json")
        return len(rows)
