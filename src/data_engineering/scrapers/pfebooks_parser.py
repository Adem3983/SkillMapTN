"""
pfebooks_parser.py - parsing des pages PFEBooks : HTML -> dict. Fonctions pures, AUCUN appel reseau.

Structure reelle observee (novembre 2026) :
  page offre (/stages/...) :
      - JSON-LD "JobPosting" (WP Job Manager) : datePosted EXACT, validThrough, ville, pays (TN), organisation
      - sections <section> avec <h2> : "Le sujet", "Missions", "Profil recherché", "Conditions du stage"
        (les ids pfeb-j-0, pfeb-j-1... sont POSITIONNELS : on se base sur le texte du <h2>, jamais sur l'id)
      - "Profil recherché" contient des champs declares : Niveau / Profil / Technologies / Compétences
      - lien vers le catalogue de l'entreprise : /catalogue/<annee>/<slug>/   (PAS le lien /catalogue/ du menu)
  page catalogue (/catalogue/<annee>/...) :
      - liste <ol class="pfeb-list"> des sujets (titre + tags de domaine)
      - visionneuse PDF : <div data-pfeb-viewer data-src="...admin-ajax.php?action=pfeb_pdf&...">  (aucune URL en .pdf)

Confidentialite : la section "Conditions du stage" contient nom de l'encadrant + email de candidature.
On n'en garde qu'une liste blanche de champs (duree, periode, effectif, lieu). Un filtre PII s'applique en plus.
"""
import json
import re
import unicodedata
from urllib.parse import urljoin

from bs4 import BeautifulSoup

BASE = "https://pfebooks.com"
PARSER_VERSION = "1.1"

PROFIL_FIELDS = {"niveau", "profil", "technologies", "competences"}
COND_FIELDS = {"duree", "periode", "effectif", "lieu"}          # liste blanche : pas d'encadrant, pas d'email
SECTION_KEYS = (("le sujet", "sujet"), ("mission", "missions"), ("profil", "profil"), ("condition", "conditions"))

# emails (y compris "nom [at] domaine.tn") et numeros tunisiens a 8 chiffres.
# Les NOMS de personnes ecrits dans le texte libre ne sont PAS detectes.
PII_RE = re.compile(
    r"[\w.+-]+\s*(?:@|\[\s*at\s*\]|\(\s*at\s*\))\s*[\w-]+(?:\.[\w-]+)+"
    r"|(?<![\w.])(?:\(?(?:\+|00)\s?216\)?[\s.-]*)?"
    r"(?:[24579]\d{7}|[24579]\d[\s.-]\d{3}[\s.-]\d{3}|[24579]\d(?:[\s.-]\d{2}){3})(?!\w)",
    re.I)
CAT_URL_RE = re.compile(r"^https?://[^/]+/catalogue/\d{4}/[^/?#]+/?$")   # /catalogue/2026/pfe-book-xxx/
MONTHS = {"janvier": 1, "fevrier": 2, "mars": 3, "avril": 4, "mai": 5, "juin": 6, "juillet": 7,
          "aout": 8, "septembre": 9, "octobre": 10, "novembre": 11, "decembre": 12}
_SPLIT_RE = re.compile(r"[;,](?![^()]*\))")                      # virgule hors parentheses


# ----------------------------------------------------------------------------- utilitaires
def clean_text(s):
    s = unicodedata.normalize("NFC", s or "").replace("\u00a0", " ")
    return re.sub(r"\s+", " ", s).strip()


def _slug(s):
    s = unicodedata.normalize("NFKD", s or "")
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def scrub_pii(s):
    return PII_RE.sub("[masque]", s or "")


def parse_fr_date(s):
    """'29 novembre 2026' -> '2026-11-29' ('' si illisible)."""
    m = re.search(r"(\d{1,2})\s+([^\W\d_]+)\s+(\d{4})", s or "")
    mon = MONTHS.get(_slug(m.group(2))) if m else None
    return f"{m.group(3)}-{mon:02d}-{int(m.group(1)):02d}" if mon else ""


def split_terms(value):
    """'ROS 2, micro-ROS, Python (pandas, numpy)' -> ['ROS 2','micro-ROS','Python (pandas, numpy)']"""
    out, seen = [], set()
    for t in _SPLIT_RE.split(value or ""):
        t = clean_text(t).strip(" .")
        if t and t.lower() not in seen:
            seen.add(t.lower())
            out.append(t)
    return out


def _section_key(heading):
    n = _slug(heading)
    for prefix, key in SECTION_KEYS:
        if n.startswith(prefix):
            return key
    return None


def _prose_text(box):
    items = [clean_text(e.get_text(" ", strip=True)) for e in box.find_all(["p", "li"])]
    items = [i for i in items if i]
    return " . ".join(items) if items else clean_text(box.get_text(" ", strip=True))


def _label_value(el):
    """<li><strong>Technologies :</strong> ROS 2, ...</li> -> ('technologies', 'ROS 2, ...')"""
    strong = el.find("strong")
    if not strong:
        return "", ""
    label = clean_text(strong.get_text(" ", strip=True))
    full = clean_text(el.get_text(" ", strip=True))
    value = full[len(label):] if full.startswith(label) else full.replace(label, "", 1)
    return _slug(label), clean_text(value.lstrip(" :"))


def _jobposting(soup):
    for s in soup.find_all("script", type="application/ld+json"):
        try:
            data = json.loads(s.get_text())
        except ValueError:
            continue
        for node in (data if isinstance(data, list) else [data]):
            if isinstance(node, dict) and node.get("@type") == "JobPosting":
                return node
    return {}


def _sections_from_ld(ld):
    """Secours si le HTML change : la description JSON-LD contient les memes sections (<h3>)."""
    parts = re.split(r"<h3[^>]*>(.*?)</h3>", ld.get("description") or "", flags=re.S)
    out = {}
    if parts and parts[0].strip():
        out["sujet"] = BeautifulSoup(parts[0], "html.parser")
    for i in range(1, len(parts) - 1, 2):
        key = _section_key(BeautifulSoup(parts[i], "html.parser").get_text())
        if key and key not in out:
            out[key] = BeautifulSoup(parts[i + 1], "html.parser")
    return out


# ----------------------------------------------------------------------------- page offre
def parse_offer(html, url=""):
    soup = BeautifulSoup(html, "html.parser")
    ld = _jobposting(soup)

    # 1) sections du HTML, reperees par le texte du <h2>
    boxes = {}
    for sec in soup.select("section.pfeb-section, section.pfeb-jobsec"):
        h2, prose = sec.find("h2"), sec.select_one(".pfeb-prose")
        if not h2 or not prose:
            continue                                   # ex. "Les autres sujets" : pas de .pfeb-prose
        key = _section_key(h2.get_text(" ", strip=True))
        if key and key not in boxes:
            boxes[key] = prose
    # 2) secours JSON-LD pour les sections absentes
    for key, box in _sections_from_ld(ld).items():
        boxes.setdefault(key, box)

    texts, fields = {}, {}
    for key, box in boxes.items():
        texts[key] = scrub_pii(_prose_text(box))
        for el in box.find_all(["li", "p"]):
            label, value = _label_value(el)
            if not label:
                continue
            if (key == "profil" and label in PROFIL_FIELDS) or (key == "conditions" and label in COND_FIELDS) \
                    or (key == "missions" and label == "livrables"):
                fields.setdefault(label, scrub_pii(value))

    # identite / meta
    h1 = soup.select_one("h1.pfeb-hero__title") or soup.find("h1")
    comp = soup.select_one(".pfeb-hero__company strong")
    org = ld.get("hiringOrganization") or {}
    loc = ld.get("jobLocation") or {}
    loc = loc[0] if isinstance(loc, list) and loc else loc
    addr = (loc.get("address") or {}) if isinstance(loc, dict) else {}

    date_pub = (ld.get("datePosted") or "")[:10]
    if not date_pub:
        d = soup.select_one(".pfeb-stats__date strong")
        date_pub = parse_fr_date(d.get_text()) if d else ""

    article = soup.select_one("article.job_listing") or soup.find("article")
    job_types = [c[len("job-type-"):] for c in (article.get("class") or []) if c.startswith("job-type-")] if article else []

    # catalogue de l'entreprise : /catalogue/<annee>/<slug>/  (surtout pas /catalogue/ du menu)
    catalogue_url = ""
    for a in soup.select("a[href]"):
        href = urljoin(url or BASE, a["href"])
        if CAT_URL_RE.match(href):
            catalogue_url = href
            break

    autres = []
    for a in soup.select("#pfeb-j-autres a.pfeb-row__link[href]"):
        href = urljoin(url or BASE, a["href"])
        if href != url and href not in autres:
            autres.append(href)
    end_link = soup.select_one(".pfeb-jobs-end a")                       # "Voir les 9 offres d'Elite Robotique"
    m = re.search(r"(\d+)\s+offres?", end_link.get_text(" ")) if end_link else None

    tech, comps = split_terms(fields.get("technologies", "")), split_terms(fields.get("competences", ""))
    n_chars = sum(len(texts.get(k, "")) for k in ("sujet", "missions", "profil"))
    if tech or comps:
        qualite = "riche"
    elif n_chars >= 200:
        qualite = "moyenne"
    else:
        qualite = "insuffisante"

    return {
        "titre": clean_text(h1.get_text(" ")) if h1 else clean_text(ld.get("title", "")),
        "entreprise": clean_text(comp.get_text(" ")) if comp else clean_text(org.get("name", "")),
        "date_publication": date_pub,                       # exacte (JSON-LD) -> plus de "il y a 3 jours"
        "valid_through": (ld.get("validThrough") or "")[:10],
        "pays": addr.get("addressCountry", ""),             # 'TN' ... le site contient aussi FR, EG, IN, MA...
        "ville": addr.get("addressLocality", ""),
        "job_types": job_types,
        "niveau": fields.get("niveau", ""),
        "profil_metier": fields.get("profil", ""),
        "technologies": tech,
        "competences": comps,
        "duree": fields.get("duree", ""),
        "periode": fields.get("periode", ""),
        "effectif": fields.get("effectif", ""),
        "lieu_stage": fields.get("lieu", ""),
        "texte_sujet": texts.get("sujet", ""),
        "texte_missions": texts.get("missions", ""),
        "texte_profil": texts.get("profil", ""),
        # volontairement ABSENT : texts["conditions"] (encadrant, email, candidature)
        "catalogue_url": catalogue_url,
        "autres_offres": autres,
        "nb_offres_entreprise": int(m.group(1)) if m else None,
        "qualite_texte": qualite,
        "parser_version": PARSER_VERSION,
    }


# ----------------------------------------------------------------------------- page catalogue
def parse_catalogue(html, url=""):
    """Metadonnees d'un PFE Book. NE telecharge PAS le PDF : on renvoie seulement l'URL de la visionneuse."""
    soup = BeautifulSoup(html, "html.parser")
    viewer = soup.select_one("[data-pfeb-viewer]")
    title = soup.select_one("h1.title .title-span") or soup.find("h1")
    article = soup.find("article")
    classes = (article.get("class") or []) if article else []

    sujets = []
    for li in soup.select("ol.pfeb-list li.pfeb-row"):
        t = li.select_one(".pfeb-row__title")
        a = li.select_one("a[href]")
        sujets.append({
            "numero": clean_text(li.select_one(".pfeb-row__num").get_text()) if li.select_one(".pfeb-row__num") else "",
            "titre": clean_text(t.get_text(" ")) if t else "",
            "tags": [clean_text(x.get_text(" ")) for x in li.select(".pfeb-row__tag")],
            "url": urljoin(url or BASE, a["href"]) if a else "",
        })

    pub = soup.find("meta", attrs={"property": "article:published_time"})
    jobs = soup.select_one("a.pfeb-jobs[href]")
    return {
        "entreprise": clean_text(title.get_text(" ")) if title else "",
        "date_publication": (pub.get("content") or "")[:10] if pub else "",
        "categories_site": [c[len("category-"):] for c in classes if c.startswith("category-")],
        "mots_cles": [clean_text(a.get_text()) for a in soup.select(".single-post-tags a[rel~=tag]")],
        "sujets": sujets,
        "pdf_viewer_url": viewer.get("data-src", "") if viewer else "",
        "offres_url": urljoin(url or BASE, jobs["href"]) if jobs else "",
        "parser_version": PARSER_VERSION,
    }
