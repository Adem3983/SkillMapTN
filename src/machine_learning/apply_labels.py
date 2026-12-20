"""Fill the empty `category` cells of labels.csv with the reviewed proposals.

Run:  python -m src.machine_learning.apply_labels
Only EMPTY cells are filled: labels you already wrote are never overwritten.
"""
import pandas as pd

from .config import LABELS_FILE

CODES = {"D": "Data & BI", "S": "Software Development", "N": "Systems & Networks",
         "C": "Cloud / DevOps / Cybersecurity", "E": "Embedded & IoT", "X": "Non-IT"}

PROPOSALS = """
1:X 2:X 3:E 4:S 5:S 6:X 7:S 8:X 9:X 10:X
11:S 12:S 13:D 14:S 15:X 16:S 17:C 18:C 19:C 20:C
21:E 22:E 23:E 24:E 25:E 26:D 27:S 28:D 29:D 30:S
31:S 32:S 33:S 34:X 35:S 36:S 37:X 38:X 39:X 40:S
41:X 42:X 43:X 44:S 45:S 46:S 47:S 48:S 49:S 50:S
51:D 52:X 53:X 54:X 55:S 56:X 57:X 58:X 59:X 60:X
61:X 62:D 63:S 64:S 65:S 66:X 67:X 68:X 69:X 70:D
71:D 72:X 73:S 74:X 75:D 76:X 77:C 78:D 79:D 80:D
81:S 82:C 83:C 84:S 85:S 86:C 87:D 88:D 89:N 90:X
91:X 92:X 93:X 94:X 95:X 96:X 97:X 98:X 99:S 100:X
101:X 102:X 103:X 104:X 105:X 106:X 107:X 108:X 109:X 110:X
"""


def main():
    df = pd.read_csv(LABELS_FILE, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    df.to_csv(LABELS_FILE.with_name("labels_backup.csv"), index=False, encoding="utf-8-sig")
    props = dict(p.split(":") for p in PROPOSALS.split())
    empty = df["category"].str.strip() == ""
    df.loc[empty, "category"] = df.loc[empty, "job_id"].map(props).map(CODES).fillna("")
    df.to_csv(LABELS_FILE, index=False, encoding="utf-8-sig")
    print(f"{int(empty.sum())} cells filled (backup: labels_backup.csv)")
    print(df["category"].value_counts().to_string())


if __name__ == "__main__":
    main()