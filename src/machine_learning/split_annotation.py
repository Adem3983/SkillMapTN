"""Split labels.csv (empty template) between the 5 members.

Run:  python -m src.machine_learning.split_annotation

- 15 jobs are annotated by BOTH M3 and M4 (to compute Cohen's kappa later)
- all other jobs are split evenly between M1..M5
- writes data/annotated/annotation_M1.csv ... annotation_M5.csv
- never overwrites existing annotation files
"""
import pandas as pd

from .config import ANNOTATED_DIR, LABELS_FILE, SEED

PAIR = (3, 4)       # the two members who annotate the shared batch
N_SHARED = 15       # size of the shared batch
N_MEMBERS = 5


def main():
    if any((ANNOTATED_DIR / f"annotation_M{m}.csv").exists() for m in range(1, N_MEMBERS + 1)):
        print("Annotation files already exist: nothing was overwritten.")
        return

    df = pd.read_csv(LABELS_FILE, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    df.columns = [c.strip().lower() for c in df.columns]
    df = df.drop_duplicates("job_id")[["job_id", "title", "description"]]
    df = df[df["description"].str.strip() != ""]               # do not annotate empty texts
    df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)   # fixed shuffle
    df["category"] = ""      # <- to be filled by the annotator
    df["notes"] = ""         # <- doubts, to discuss in the common session

    n_shared = min(N_SHARED, len(df) // 4)
    shared, rest = df.iloc[:n_shared], df.iloc[n_shared:]

    ANNOTATED_DIR.mkdir(parents=True, exist_ok=True)
    for m in range(1, N_MEMBERS + 1):
        part = rest.iloc[m - 1::N_MEMBERS]                     # round-robin split
        if m in PAIR:
            part = pd.concat([part, shared.sample(frac=1, random_state=m)])  # other order for each
        part.to_csv(ANNOTATED_DIR / f"annotation_M{m}.csv", index=False, encoding="utf-8-sig")
        print(f"annotation_M{m}.csv : {len(part)} jobs")

    print(f"\n{len(df)} jobs in total, {n_shared} annotated twice (M{PAIR[0]} and M{PAIR[1]}).")


if __name__ == "__main__":
    main()