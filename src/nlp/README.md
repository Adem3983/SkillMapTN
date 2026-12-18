# Member 2 — NLP & Skill Extraction

## Responsibilities
- Preprocess job descriptions.
- Extract technical skills using NLP and skill dictionaries.
- Normalize synonyms and skill variations.
- Preserve evidence for extracted skills.

## Main Deliverable
`data/processed/jobs_with_skills.csv` = the 7 columns of `cleaned_jobs.csv` plus:

| Column | Description |
|---|---|
| `skills` | JSON list of canonical skill names |
| `skill_evidence` | JSON list of evidence: skill, category, matched text, source (list/text/title), section, context |
| `has_skills` | at least one skill extracted (extra column) |
| `is_it` | at least one skill from an IT category (extra column, heuristic) |

## Files
| File | Role |
|---|---|
| `preprocessing.py` | text normalization, sections (sujet / missions / profil), skills-line detection, language detection |
| `skills_taxonomy.json` | canonical skills, aliases, category, `scope` (any / no_sujet / list_only) |
| `skill_normalizer.py` | `normalize_skill()` / `normalize_skills()`: any spelling -> canonical name (also usable for student skills) |
| `skill_extractor.py` | `extract_job_skills(title, description)`: pass 1 explicit list, pass 2 spaCy PhraseMatcher; `extract_skills()` keeps the old signature |
| `build_jobs_with_skills.py` | produces `jobs_with_skills.csv` and `jobs_nlp_enriched.csv` |
| `eda.py` | exploratory analysis, writes `data/processed/nlp_eda/` (incl. `unmapped_terms.csv`) |
| `make_gold_sample.py`, `evaluate_extractor.py` | annotation sample and precision / recall |
| `skills_extractor.py` | original dictionary extractor (Data Engineering validator), kept unchanged |

## Usage (from the repository root)
```bash
python -m pytest tests/test_nlp.py -v
python -m src.nlp.eda
python -m src.nlp.build_jobs_with_skills
python -m src.nlp.make_gold_sample        # then fill gold_skills by hand
python -m src.nlp.evaluate_extractor
```

## Rules
- A skill is returned only if an alias appears in the text; nothing is inferred.
- `list_only` skills (R, C, Go, SD...) are accepted only inside an explicit skills list.
- `no_sujet` skills (IAM) are ignored in the "Le sujet" section (company description).
- A skill strictly contained in a longer one (SQL in SQL Server) is dropped.
- Skills found only in a degree title ("Bac+5 en Data Science") are ignored.
- Category `Concept général` (Intelligence artificielle, Tableaux de bord, Data Analytics, Data Science) and `Normes & Domaine` are not counted as IT.

## Evaluation (30 annotated offers)
| Measure | Precision | Recall | F1 |
|---|---|---|---|
| First measurement | 81.1 % | 96.1 % | 88.0 % |
| After corrections (same 30 offers) | 98.9 % | 100 % | 99.4 % |

The second row is optimistic: extractor and annotation were corrected after seeing the errors on the same sample.
The annotation draft was prepared with assistance and reviewed manually.

## Known limitations
- Dictionary-based: only skills present in the taxonomy are found.
- Evaluated on 30 offers only; the dataset is mostly PFE internship subjects, not classic job ads.
- No lemmatization: alias matching with accent folding covers the need.
- A department name can be read as a skill (e.g. "département ERP").