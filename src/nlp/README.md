# Member 2 — NLP & Skill Extraction

## Responsibilities
- Preprocess job descriptions.
- Extract technical skills using NLP and skill dictionaries.
- Normalize synonyms and skill variations.
- Preserve evidence for extracted skills.

## Main Deliverable
A dataset containing extracted skills: data/processed/jobs_with_skills.csv

## Existing code
- `skills_extractor.py` — dictionary/alias-based skill extraction (canonical names, FR/EN aliases, case-sensitive
  acronyms via the `=` prefix). Provided with the Data Engineering pipeline, which only uses it to compute the
  heuristic `is_it` flag (`src/data_engineering/validator.py`). Member 2 owns it: it can be extended or replaced,
  as long as `extract_skills(text, with_evidence=False)` keeps working for the validator.
