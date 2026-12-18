"""Tire 30 annonces au hasard pour l'annotation manuelle (python -m src.nlp.make_gold_sample)."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data" / "processed" / "cleaned_jobs.csv"
OUT = ROOT / "data" / "annotated" / "gold_sample.csv"


def main(n=30, seed=42):
    if OUT.exists():
        print(f"{OUT} existe deja : je ne l'ecrase pas (supprime-le pour recommencer).")
        return
    df = pd.read_csv(SRC, dtype=str, keep_default_na=False)
    sample = df.sample(n=min(n, len(df)), random_state=seed)
    sample = sample.sort_values("job_id", key=lambda s: s.astype(int))
    out = sample[["job_id", "title", "description"]].copy()
    out["gold_skills"] = ""
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"{len(out)} annonces ecrites dans {OUT}")


if __name__ == "__main__":
    main()