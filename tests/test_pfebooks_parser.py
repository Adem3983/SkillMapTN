"""
Tests du parser PFEBooks. Lancer :   python -m unittest -v test_pfebooks_parser

Utilise les VRAIES pages sauvegardees par save_fixtures.py (dossier fixtures/).
Si un test echoue apres un changement du site : le site a probablement modifie son HTML -> mettre a jour parfois pfebooks_parser.py.
"""
import json
import os
import pathlib
import unittest

from src.data_engineering.scrapers.pfebooks_parser import parse_catalogue, parse_fr_date, parse_offer, scrub_pii, split_terms

FIX = pathlib.Path(os.getenv("PFEB_FIXTURES", pathlib.Path(__file__).parent / "fixtures"))
OFFER_F = FIX / "stages_er-ros-robot-educatif-autonome-ros2-elite-robotique-mahdia.html"
CAT_F = FIX / "catalogue_2026_pfe-book-sim3d-2026-2027.html"
OFFER_URL = "https://pfebooks.com/stages/er-ros-robot-educatif-autonome-ros2-elite-robotique-mahdia/"


@unittest.skipUnless(OFFER_F.exists(), f"fixture absente : {OFFER_F}")
class TestOffre(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.o = parse_offer(OFFER_F.read_text(encoding="utf-8"), OFFER_URL)

    def test_identite(self):
        self.assertEqual(self.o["titre"], "ER-ROS : robot éducatif autonome sous ROS 2")
        self.assertEqual(self.o["entreprise"], "Elite Robotique")

    def test_date_exacte_et_lieu(self):
        self.assertEqual(self.o["date_publication"], "2026-11-29")
        self.assertEqual(self.o["pays"], "TN")
        self.assertEqual(self.o["ville"], "Mahdia")

    def test_champs_declares(self):
        self.assertEqual(self.o["niveau"], "Ingénieur")
        self.assertIn("SLAM", self.o["competences"])
        self.assertIn("ROS 2", self.o["competences"])
        self.assertIn("ESP32", self.o["technologies"])
        self.assertEqual(self.o["qualite_texte"], "riche")

    def test_conditions_liste_blanche(self):
        self.assertEqual(self.o["duree"], "4 à 6 mois")
        self.assertEqual(self.o["effectif"], "Binôme")

    def test_aucune_donnee_personnelle(self):
        blob = json.dumps(self.o, ensure_ascii=False).lower()
        self.assertNotIn("@", blob)
        self.assertNotIn("bouzidi", blob)

    def test_catalogue_de_l_entreprise_et_pas_celui_du_menu(self):
        # bug v3 : le premier lien contenant /catalogue/ est celui du menu (https://pfebooks.com/catalogue/)
        self.assertEqual(self.o["catalogue_url"],
                         "https://pfebooks.com/catalogue/2026/pfe-book-eliterobotique-2026-2027/")

    def test_autres_offres_pas_melangees_au_texte(self):
        self.assertEqual(len(self.o["autres_offres"]), 8)
        self.assertNotIn(OFFER_URL, self.o["autres_offres"])
        self.assertEqual(self.o["nb_offres_entreprise"], 9)
        texte = " ".join(self.o[k] for k in ("texte_sujet", "texte_missions", "texte_profil"))
        self.assertNotIn("TinyML", texte)          # titre d'un AUTRE sujet : ne doit pas contaminer les competences

    def test_secours_json_ld_si_html_change(self):
        # page sans aucune <section> : on doit retrouver missions + competences via le JSON-LD
        ld = {"@type": "JobPosting", "datePosted": "2026-11-29T12:00:00+01:00",
              "description": "<p>Intro</p><h3>Missions</h3><ul><li>Python et SQL</li></ul>"
                             "<h3>Profil recherché</h3><ul><li><strong>Compétences :</strong> Python, SQL</li></ul>"
                             "<h3>Conditions du stage</h3><ul><li><strong>Candidature :</strong> a@b.tn</li></ul>"}
        html = f'<html><body><script type="application/ld+json">{json.dumps(ld)}</script></body></html>'
        o = parse_offer(html)
        self.assertEqual(o["competences"], ["Python", "SQL"])
        self.assertIn("Python et SQL", o["texte_missions"])
        self.assertNotIn("a@b.tn", json.dumps(o))


@unittest.skipUnless(CAT_F.exists(), f"fixture absente : {CAT_F}")
class TestCatalogue(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = parse_catalogue(CAT_F.read_text(encoding="utf-8"), "https://pfebooks.com/catalogue/2026/pfe-book-sim3d-2026-2027/")

    def test_visionneuse_pdf_sans_extension_pdf(self):
        # bug v3 : cherchait une URL en .pdf ; le site utilise admin-ajax.php?action=pfeb_pdf
        self.assertIn("action=pfeb_pdf", self.c["pdf_viewer_url"])
        self.assertNotIn("#038", self.c["pdf_viewer_url"])

    def test_sujets_et_tags(self):
        self.assertEqual(len(self.c["sujets"]), 3)
        self.assertIn("Simulation numérique", self.c["sujets"][0]["tags"])
        self.assertIn("Data Science", self.c["sujets"][2]["tags"])

    def test_categories_du_site(self):
        self.assertIn("informatique-ia-data", self.c["categories_site"])
        self.assertEqual(self.c["entreprise"], "SIM3D")
        self.assertEqual(self.c["date_publication"], "2026-11-28")


class TestUtilitaires(unittest.TestCase):
    def test_split_terms_respecte_les_parentheses(self):
        self.assertEqual(split_terms("ROS 2, Python (pandas, numpy), SQL ; ROS 2"),
                         ["ROS 2", "Python (pandas, numpy)", "SQL"])

    def test_date_fr(self):
        self.assertEqual(parse_fr_date("Publié le 29 novembre 2026"), "2026-11-29")
        self.assertEqual(parse_fr_date("1 août 2026"), "2026-08-01")
        self.assertEqual(parse_fr_date("n'importe quoi"), "")

    def test_pii(self):
        s = scrub_pii("Écrire à jean.dupont@exemple.tn ou +216 90265796, stage 2026-2027")
        self.assertNotIn("@", s)
        self.assertNotIn("90265796", s)
        self.assertIn("2026-2027", s)


if __name__ == "__main__":
    unittest.main()
