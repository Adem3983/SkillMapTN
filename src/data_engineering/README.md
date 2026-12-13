# Member 1 — Data Engineering

## Responsibilities
- Collect job offers from authorized sources.
- Clean and normalize job descriptions.
- Validate records and handle missing values.
- Detect and remove duplicate offers.

## Main Deliverable
A validated dataset: `data/processed/cleaned_jobs.csv`

## Pipeline

```text
Source (PFEBooks / CSV / JSON)
   -> brut (emails/téléphones masqués) -> nettoyage -> validation -> déduplication
   -> SQLite (data/raw/skillmap.db) -> collector.py -> cleaned_jobs.csv / get_job_data()
```

| Fichier | Rôle |
|---|---|
| `scrapers/base.py`, `pfebooks.py`, `file_import.py` | sources (une annonce à la fois) |
| `scrapers/pfebooks_parser.py` | HTML → dictionnaire (+ masquage des données personnelles) |
| `cleaner.py`, `validator.py`, `deduplicator.py` | traitement d'une annonce |
| `database.py` | SQLite (schéma, écriture, stats, export) |
| `monitor.py` | orchestration + ligne de commande |
| `scheduler.py` | collectes périodiques |
| `collector.py` | **interface vers les autres modules** : `get_job_data()`, `export_cleaned_jobs()` |
| `config/sources.json` | configuration des sources (délai, limites, autorisation) |
| `../../app/job_monitor.py` | interface Streamlit « Job Monitor » |

## Installation
Depuis la **racine du dépôt** :

```bash
pip install -r requirements.txt
cp .env.example .env        # puis renseigner SCRAPER_CONTACT (votre email, utilisé dans le User-Agent)
```

Compléter `config/sources.json` → `authorization.reference` (date, signataire, emplacement de la preuve) et
vérifier que `delay_seconds`, `detail_limit` et `interval_minutes` respectent l'autorisation obtenue.

## Utilisation (toujours depuis la racine du dépôt)

```bash
# 1. Tests sans réseau
python -m pytest tests -v

# 2. Reprendre un ancien CSV (ex. pfebooks_stages.csv)
python -m src.data_engineering.monitor import chemin/pfebooks_stages.csv

# 3. Pages réelles pour les tests du parser (tests/fixtures/, ignoré par Git), puis refaire l'étape 1
python -m src.data_engineering.save_fixtures

# 4. Petite collecte d'essai (--limit = pages de DÉTAIL ; --pages = pages de LISTE)
python -m src.data_engineering.monitor collect --limit 5 --pages 2

# 5. Produire le livrable du module
python -m src.data_engineering.monitor export-cleaned            # -> data/processed/cleaned_jobs.csv
python -m src.data_engineering.monitor export-cleaned --it-only  # annonces is_it seulement (heuristique)

# 6. Interface
streamlit run app/job_monitor.py

# 7. Planification (après validation des étapes 1 à 6 ; le programme doit rester ouvert)
python -m src.data_engineering.scheduler
```

Autres commandes : `monitor stats`, `monitor export data/raw/annonces.csv` (ou `.json`, pour Excel).

## Interface avec les autres modules

```python
from src.data_engineering.collector import get_job_data
jobs = get_job_data()   # [{"job_id", "source", "source_url", "title", "description", "location", "posted_date"}, ...]
```

- Seules les annonces **uniques** sont retournées (doublons exacts exclus).
- Toutes les valeurs sont des `str` (jamais `None`) ; `posted_date` est `AAAA-MM-JJ` ou `""`.
- Base absente → `FileNotFoundError` explicite ; base vide → `[]`. Aucune donnée n'est inventée.
- `cleaned_jobs.csv` est écrit en UTF-8 **sans BOM**, colonnes du contrat 4.1 de `docs/integration_guide.md`.
- Les tools des agents (`src/agents/tools.py`) utilisent encore le mock : le remplacement est à faire avec le Membre 5.

## Règles du pipeline
- Compteurs : reçues = nouvelles + mises à jour + doublons + déjà vues + rejetées + échecs + en attente.
  Les erreurs de connexion sont comptées à part.
- Doublon exact : même titre, entreprise, description et lieu après normalisation. Conservé, marqué
  (`duplicate_of`) et exclu des exports. Quasi-doublon : même titre et entreprise, signalé seulement.
- Désactivation : seulement après une liste complète sans erreur de connexion ; annulée si plus de 50 % des
  annonces actives disparaissent (à partir de 10 annonces).

## Limites connues
- Les noms de personnes dans le texte libre ne sont pas masqués ; le masquage emails/téléphones (formats
  tunisiens) n'est pas exhaustif. Ne partagez pas la base sans contrôle.
- `is_it` est une heuristique à vérifier avant les statistiques. Les offres non IT ne sont pas rejetées :
  `get_job_data()` retourne tout par défaut (`only_it=True` pour filtrer).
- Un lieu sans mention de Tunis/Tunisie est rejeté avant téléchargement (vérifier les raisons de rejet).
- Une annonce déjà connue n'est pas re-téléchargée : ses modifications ne sont vues qu'avec `--refresh`.
- Si l'original d'un doublon devient inactif, la copie active reste marquée comme doublon.
- Réimporter un ancien fichier peut écraser des données plus récentes ayant la même URL.
- Le planificateur ne fonctionne que tant que le programme et la machine restent allumés.
- La base (`data/raw/skillmap.db`) et `cleaned_jobs.csv` sont ignorés par Git : ne pas les versionner.
