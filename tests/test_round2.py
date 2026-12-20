"""Tests de make_round2.py et de l'exclusion du jeu de test dans predict_corpus (donnees synthetiques)."""
import joblib
import pandas as pd
import pytest

from src.machine_learning import classifier
from src.machine_learning.make_batches import MIN_TEXT
from src.machine_learning.make_round2 import pick_round2, write_round2
from src.machine_learning.merge_labels import merge
from src.machine_learning.predict_corpus import classify_file
from src.machine_learning.train import build_pipeline, make_text

CATS = ["Non-IT"] * 5 + ["Software Development"] * 3 + ["Data & BI"] * 2 + ["Cloud / DevOps / Cybersecurity", "Systems & Networks"]


def _corpus(n=800):
    rows = []
    for i in range(n):
        net = i % 25 == 0
        rows.append({"job_id": str(i), "title": f"Poste {i}",
                     "description": ("administrateur reseau cisco vlan linux " if net else "mission generique ") + "x" * MIN_TEXT,
                     "predicted_category": CATS[i % len(CATS)], "confidence": str((i % 97) / 100),
                     "validated_category": "Non-IT" if i < 30 else pd.NA})
    return pd.DataFrame(rows)


def test_round2_size_disjoint_and_targeted():
    c = pick_round2(_corpus(), n=100, seed=1)
    assert len(c) == 100 and c["job_id"].is_unique
    assert not set(c["job_id"]) & {str(i) for i in range(30)}             # deja etiquetees : exclues
    src = _corpus().set_index("job_id")
    assert src.loc[c["job_id"], "description"].str.contains("cisco").sum() >= 15   # groupe reseau repere
    assert {"predit_reseaux", "mots_cles_reseaux", "frontiere_software_data"} <= set(c["group"])


def test_round2_not_enough_data():
    with pytest.raises(ValueError):
        pick_round2(_corpus(50), n=100)


def test_write_round2_blind_and_no_overwrite(tmp_path):
    c = pick_round2(_corpus(), n=100, seed=1)
    write_round2(c, tmp_path / "a.csv", tmp_path / "p.csv")
    a = pd.read_csv(tmp_path / "a.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")
    assert list(a.columns) == ["job_id", "title", "description", "category", "notes"] and (a["category"] == "").all()
    p = pd.read_csv(tmp_path / "p.csv", dtype=str, encoding="utf-8-sig")
    assert set(p["batch"]) == {"train"} and "group" in p.columns
    with pytest.raises(FileExistsError):
        write_round2(c, tmp_path / "a.csv", tmp_path / "p.csv")


def test_merge_accepts_round2_file(tmp_path):
    c = pick_round2(_corpus(), n=60, seed=1)
    write_round2(c, tmp_path / "annotation_round2.csv", tmp_path / "batch_plan_round2.csv")
    a = pd.read_csv(tmp_path / "annotation_round2.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")
    a["category"] = "Non-IT"
    a.to_csv(tmp_path / "annotation_round2.csv", index=False)
    pd.DataFrame(columns=["job_id", "title", "description", "category"]).to_csv(tmp_path / "labels.csv", index=False)
    r = merge(ann_dir=tmp_path, labels_file=tmp_path / "labels.csv", test_file=tmp_path / "test.csv",
              plan_file=tmp_path / "batch_plan_round2.csv", pattern="annotation_round2.csv")
    assert r["added_train"] == 60 and r["added_test"] == 0


def test_predict_corpus_excludes_test_labels_from_queue(tmp_path):
    classifier._load.cache_clear()
    seeds = {"Data & BI": "data analyst power bi sql", "Software Development": "developpeur java spring api",
             "Non-IT": "marketing community management contenu"}
    tr = pd.DataFrame([{"title": c.split()[0], "description": f"{t} v{i}", "category": c}
                       for c, t in seeds.items() for i in range(12)])
    model = tmp_path / "m.joblib"
    joblib.dump({"pipeline": build_pipeline("linear_svm").fit(make_text(tr), tr["category"]), "meta": {}}, model)
    pd.DataFrame({"job_id": ["1", "2", "3"], "title": ["a", "b", "c"],
                  "description": ["power bi sql data " + "x" * 160, "java spring api " + "x" * 160,
                                  "marketing contenu " + "x" * 160]}).to_csv(tmp_path / "jobs.csv", index=False)
    pd.DataFrame({"job_id": ["1"], "title": ["a"], "description": ["d"], "category": ["Data & BI"]}).to_csv(tmp_path / "labels.csv", index=False)
    pd.DataFrame({"job_id": ["2"], "title": ["b"], "description": ["d"], "category": ["Software Development"]}).to_csv(tmp_path / "test_labels.csv", index=False)
    classify_file(tmp_path / "jobs.csv", tmp_path / "out.csv", tmp_path / "queue.csv", tmp_path / "labels.csv", model_path=model)
    q = pd.read_csv(tmp_path / "queue.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")
    assert list(q["job_id"]) == ["3"]                                     # ni train (1) ni test (2)