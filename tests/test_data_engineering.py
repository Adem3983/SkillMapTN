"""Tests du pipeline, sans reseau. Les annonces utilisees ici sont FICTIVES.
Lancer : python -m unittest discover -s tests -t . -v
"""
import json
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

from src.data_engineering.scrapers.base import Item, Source
from src.data_engineering.scrapers.file_import import FileSource
from src.data_engineering.scrapers.pfebooks import PFEBooksSource
from src.data_engineering.scrapers.pfebooks_parser import scrub_pii
from src.data_engineering.cleaner import clean
from src.data_engineering.database import Database
from src.data_engineering.monitor import AlreadyRunning, run_lock, run_pipeline
from src.data_engineering.validator import validate
from src.nlp.skills_extractor import extract_skills

DESC = "Annonce FICTIVE de test : développement d'une application web en Python avec une base SQL et des tests."


def ad(**kw):
    base = {"source": "test", "url": "https://exemple.test/a", "title": "Développeur Python (fictif)",
            "company": "Société Fictive", "description": DESC, "city": "Tunis", "country": "TN",
            "posted_date": "2026-11-01"}
    base.update(kw)
    return base


class ListSource(Source):
    name = "test"

    def __init__(self, ads, complete=False, errors=()):
        super().__init__()
        self.ads, self.complete, self.errors = ads, complete, list(errors)

    def fetch(self, known_keys):
        for a in self.ads:
            self.listed_keys.add(a["url"])
            yield Item("annonce", key=a["url"], raw=a)
        self.listing_complete, self.connection_errors = self.complete, self.errors


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "test.db"

    def tearDown(self):
        self.tmp.cleanup()

    def run_ads(self, ads, **kw):
        return run_pipeline(ListSource(ads, **kw), self.path)

    def rows(self, sql):
        db = Database(self.path)
        try:
            return db.query(sql)
        finally:
            db.close()


class TestFonctions(unittest.TestCase):
    def test_nettoyage(self):
        c = clean(ad(title="  Dev&amp;Ops  ", description="<p>Ligne 1</p><p>a@b.tn</p>", posted_date="05/11/2026"))
        self.assertEqual(c["title"], "Dev&Ops")
        self.assertEqual(c["description"], "Ligne 1\n[masque]")
        self.assertEqual(c["posted_date"], "2026-11-05")

    def test_validation(self):
        self.assertEqual(validate(clean(ad()), today=date(2026, 11, 29)), [])
        bad = validate(clean(ad(title="", description="", country="FR", posted_date="31/02/2026")))
        for reason in ("titre manquant", "description manquante", "date illisible",
                       "localisation hors Tunisie ou non precisee"):
            self.assertIn(reason, bad)

    def test_date_future(self):
        self.assertIn("date dans le futur", validate(clean(ad(posted_date="2027-01-01")), today=date(2026, 11, 29)))

    def test_pii(self):
        for text in ("90 26 57 96", "+216 90 265 796", "(+216) 90-265-796", "90265796", "jean [at] x.tn"):
            self.assertEqual(scrub_pii(text), "[masque]", text)
        for text in ("2026-2027", "réf 123456789", "ISO 27001"):
            self.assertEqual(scrub_pii(text), text)

    def test_taxonomie(self):
        self.assertIn("Embedded Systems", extract_skills("systèmes embarqués"))
        self.assertNotIn("Cybersecurity", extract_skills("estimation du SOC, écran IPS"))
        self.assertNotIn("Tableau", extract_skills("Tableau de bord"))


class TestPipeline(Base):
    def test_doublon_exact_et_quasi_doublon(self):
        r = self.run_ads([ad(), ad(url="https://exemple.test/b", title="DÉVELOPPEUR Python (fictif)"),
                          ad(url="https://exemple.test/c", description=DESC + " Version différente.")])
        self.assertEqual((r["new"], r["duplicates"]), (2, 1))
        jobs = self.rows("SELECT * FROM jobs ORDER BY job_id")
        self.assertEqual(jobs[1]["duplicate_of"], jobs[0]["job_id"])
        self.assertEqual(jobs[2]["near_duplicate_of"], jobs[0]["job_id"])

    def test_c_et_cpp_differents(self):
        r = self.run_ads([ad(title="Développeur C"), ad(url="https://exemple.test/b", title="Développeur C++")])
        self.assertEqual(r["duplicates"], 0)

    def test_relance_puis_mise_a_jour(self):
        self.run_ads([ad()])
        self.assertEqual(self.run_ads([ad()])["seen"], 1)
        self.assertEqual(self.run_ads([ad(description=DESC + " Nouveau.")])["updated"], 1)
        self.assertEqual(len(self.rows("SELECT * FROM jobs")), 1)
        self.assertEqual(len(self.rows("SELECT * FROM raw_items")), 2)

    def test_original_modifie_libere_sa_copie(self):
        b = ad(url="https://exemple.test/b")
        self.run_ads([ad(), b])
        self.run_ads([ad(description=DESC + " Modifié."), b])
        self.assertEqual(len(self.rows("SELECT * FROM jobs WHERE duplicate_of IS NULL")), 2)

    def test_rejet_et_brut_masque(self):
        r = self.run_ads([ad(description="court a@b.tn")])
        self.assertEqual(r["rejected"], 1)
        self.assertNotIn("a@b.tn", self.rows("SELECT payload FROM raw_items")[0]["payload"])
        self.assertEqual(self.rows("SELECT reasons FROM rejects")[0]["reasons"], "description trop courte")

    def test_une_erreur_n_arrete_pas_la_collecte(self):
        def broken(raw):
            if raw["url"].endswith("/a"):
                raise ValueError("panne simulee")
            return clean(raw)
        with mock.patch("src.data_engineering.monitor.clean", broken), self.assertLogs("pipeline", "ERROR"):
            r = self.run_ads([ad(), ad(url="https://exemple.test/b")])
        self.assertEqual((r["failed"], r["new"], r["status"]), (1, 1, "partiel"))
        self.assertEqual(len(self.rows("SELECT * FROM raw_items")), 1)   # transaction annulee

    def test_desactivation_seulement_si_liste_complete(self):
        b = ad(url="https://exemple.test/b", title="Autre poste fictif")
        self.run_ads([ad(), b])
        self.run_ads([ad()], complete=False)
        self.assertEqual(len(self.rows("SELECT * FROM jobs WHERE is_active=1")), 2)
        self.run_ads([ad()], complete=True, errors=["panne"])
        self.assertEqual(len(self.rows("SELECT * FROM jobs WHERE is_active=1")), 2)
        self.assertEqual(self.run_ads([ad()], complete=True)["deactivated"], 1)

    def test_verrou(self):
        with run_lock(self.path):
            with self.assertRaises(AlreadyRunning):
                self.run_ads([ad()])
        self.assertEqual(self.run_ads([ad()])["new"], 1)

    def test_import_export_json_aller_retour(self):
        source = Path(self.tmp.name) / "in.json"
        source.write_text(json.dumps([ad()]), encoding="utf-8")
        run_pipeline(FileSource(source), self.path)
        out = Path(self.tmp.name) / "out.csv"
        db = Database(self.path)
        self.assertEqual(db.export(out), 1)
        db.close()
        self.assertEqual(run_pipeline(FileSource(out), self.path)["new"], 0)


class Reply:
    status_code, headers = 200, {}

    def __init__(self, payload=None, text=""):
        self.payload, self.text = payload, text

    def json(self):
        return self.payload

    def raise_for_status(self):
        pass


class FakeSession:
    """Simule le site : aucune requete reelle."""
    headers = {"User-Agent": "test"}

    def __init__(self, payload):
        self.payload, self.gets = payload, []

    def request(self, method, url, **kw):
        if method == "POST":
            return Reply(self.payload)
        self.gets.append(url)
        ld = {"@type": "JobPosting", "title": "Sujet fictif", "datePosted": "2026-11-01",
              "hiringOrganization": {"name": "Société Fictive"},
              "jobLocation": {"address": {"addressCountry": "TN", "addressLocality": "Tunis"}},
              "description": f"<p>{DESC}</p><h3>Conditions du stage</h3>"
                             "<ul><li><strong>Lieu :</strong> Tunis</li></ul>"}
        return Reply(text=f'<script type="application/ld+json">{json.dumps(ld)}</script>')


class Robots:
    def can_fetch(self, *a):
        return True

    def crawl_delay(self, *a):
        return None


def li(n, place):
    return (f'<li class="job_listing"><a href="https://exemple.test/{n}"><h3>Sujet {n}</h3></a>'
            f'<div class="location">{place}</div></li>')


@mock.patch("src.data_engineering.scrapers.pfebooks.time.sleep", lambda s: None)
class TestSourcePFEBooks(Base):
    def collect(self, payload, **kw):
        session = FakeSession(payload)
        source = PFEBooksSource(session=session, robots=Robots(), **kw)
        return run_pipeline(source, self.path), session, source

    def test_filtre_tunisie_limite_et_lieu_stage(self):
        html = li(1, "Paris, France") + li(2, "Tunis, Tunisie") + li(3, "Sfax, Tunisie")
        r, session, source = self.collect({"html": html, "max_num_pages": 1}, detail_limit=1)
        self.assertEqual((r["rejected"], r["new"], r["pending"]), (1, 1, 1))
        self.assertEqual(session.gets, ["https://exemple.test/2"])
        self.assertTrue(source.listing_complete)
        self.assertEqual(self.rows("SELECT stage_location FROM jobs")[0]["stage_location"], "Tunis")

    def test_liste_vide_ou_sans_pagination_n_est_pas_complete(self):
        for payload in ({"html": "", "max_num_pages": 1}, {"html": li(1, "Tunis, Tunisie")}):
            r, _, source = self.collect(payload)
            self.assertFalse(source.listing_complete)
            self.assertEqual(r["status"], "echec")

    def test_limite_de_pages_n_est_pas_complete(self):
        _, _, source = self.collect({"html": li(1, "Tunis, Tunisie"), "max_num_pages": 3}, max_pages=1)
        self.assertFalse(source.listing_complete)

    def test_detail_connu_non_retelecharge(self):
        payload = {"html": li(2, "Tunis, Tunisie"), "max_num_pages": 1}
        self.collect(payload)
        r, session, _ = self.collect(payload)
        self.assertEqual((r["seen"], session.gets), (1, []))


if __name__ == "__main__":
    unittest.main()


class TestRobots(unittest.TestCase):
    """build_robots : meme User-Agent que le scraper, regles standard. Aucun reseau."""
    ROBOTS = "User-agent: *\nDisallow: /search/\nDisallow: /?s=\n"

    @staticmethod
    def session(status, text=""):
        s = mock.Mock()
        s.get.return_value = mock.Mock(status_code=status, text=text)
        return s

    def test_liste_autorisee_quand_robots_ne_l_interdit_pas(self):
        from src.data_engineering.scrapers.pfebooks import LIST_URL, build_robots
        rp = build_robots(self.session(200, self.ROBOTS))
        self.assertTrue(rp.can_fetch("ProjetEtudiant-Scraper/5.0", LIST_URL))
        self.assertFalse(rp.can_fetch("ProjetEtudiant-Scraper/5.0", "https://pfebooks.com/search/x"))

    def test_regle_disallow_respectee(self):
        from src.data_engineering.scrapers.pfebooks import LIST_URL, build_robots
        rp = build_robots(self.session(200, "User-agent: *\nDisallow: /jm-ajax/\n"))
        self.assertFalse(rp.can_fetch("x", LIST_URL))

    def test_erreur_serveur_ou_reseau_interdit_par_prudence(self):
        import requests
        from src.data_engineering.scrapers.pfebooks import LIST_URL, build_robots
        self.assertFalse(build_robots(self.session(503)).can_fetch("x", LIST_URL))
        s = mock.Mock()
        s.get.side_effect = requests.ConnectionError("down")
        self.assertFalse(build_robots(s).can_fetch("x", LIST_URL))

    def test_robots_absent_tout_permis(self):
        from src.data_engineering.scrapers.pfebooks import LIST_URL, build_robots
        self.assertTrue(build_robots(self.session(404)).can_fetch("x", LIST_URL))