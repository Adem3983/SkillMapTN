"""Compare l'extracteur a l'annotation manuelle (python -m src.nlp.evaluate_extractor)."""
import re
from pathlib import Path

import pandas as pd

from .skill_extractor import extract_job_skills
from .skill_normalizer import normalize_skill, skill_category

ROOT = Path(__file__).resolve().parents[2]
GOLD = ROOT / "data" / "annotated" / "gold_sample.csv"
REPORT = ROOT / "data" / "annotated" / "eval_report.txt"
EXCLUDED = {"Concept général", "Normes & Domaine"}   # concepts et normes : non evalues


def read_gold(path):
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return pd.read_csv(path, sep=None, engine="python", dtype=str,
                               keep_default_na=False, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError("Encodage du fichier illisible")


def parse_gold(cell):
    cell = (cell or "").strip()
    if not cell:
        return None                      # pas encore annotee
    if cell.upper() in {"AUCUNE", "AUCUN", "NONE", "-"}:
        return set()
    out = set()
    for raw in re.split(r"[;,\n|]+", cell):
        raw = raw.strip()
        if raw:
            out.add(normalize_skill(raw) or raw)
    return out


def keep(skills):
    return {s for s in skills if skill_category(s) not in EXCLUDED}


def main():
    df = read_gold(GOLD)
    tp = fp = fn = 0
    lines, unknown = [], set()
    for r in df.to_dict("records"):
        gold = parse_gold(r["gold_skills"])
        if gold is None:
            continue
        gold = keep(gold)
        pred = keep(extract_job_skills(r["title"], r["description"])["skills"])
        tp += len(gold & pred); fp += len(pred - gold); fn += len(gold - pred)
        unknown |= {g for g in gold - pred if skill_category(g) is None}
        if pred != gold:
            lines.append(f"[{r['job_id']}] {r['title'][:60]}\n   en trop (faux positifs) : {sorted(pred - gold)}"
                         f"\n   manquants (rates)       : {sorted(gold - pred)}")
    n = sum(parse_gold(x) is not None for x in df["gold_skills"])
    if n == 0:
        print("Aucune annonce annotee : remplis la colonne gold_skills.")
        return
    p = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * rc / (p + rc) if p + rc else 0.0
    head = [f"Annonces annotees : {n}", f"Vrais positifs {tp} | Faux positifs {fp} | Rates {fn}",
            f"Precision {p:.1%} | Rappel {rc:.1%} | F1 {f1:.1%}", ""]
    if unknown:
        head += ["Competences annotees mais absentes de la taxonomie (a ajouter) :", f"  {sorted(unknown)}", ""]
    text = "\n".join(head + lines)
    REPORT.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()