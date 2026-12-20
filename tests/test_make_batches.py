"""Tests de make_batches.py sur un corpus synthetique."""
import numpy as np
import pandas as pd
import pytest

from src.machine_learning.make_batches import MIN_TEXT, N_SHARED, pick_batches, write_batches

CATS = ["Non-IT"] * 5 + ["Software Development"] * 3 + ["Data & BI"] * 2 + ["Cloud / DevOps / Cybersecurity", "Embedded & IoT"]


def _corpus(n=600):
    rows = []
    for i in range(n):
        net = i % 40 == 0
        rows.append({"job_id": str(i), "title": f"Poste {i}",
                     "description": ("administrateur reseau cisco vlan linux " if net else "mission generique ") + "x" * MIN_TEXT,
                     "predicted_category": CATS[i % len(CATS)],
                     "validated_category": "Non-IT" if i < 20 else np.nan})
    return pd.DataFrame(rows)


def test_pick_batches_sizes_and_disjoint():
    b = pick_batches(_corpus(), n_test=40, n_train=80, seed=1)
    assert (b["batch"] == "test").sum() == 40 and (b["batch"] == "train").sum() == 80
    assert b["job_id"].is_unique                                  # aucun chevauchement test/train
    assert not set(b["job_id"]) & {str(i) for i in range(20)}    # deja etiquetees : exclues


def test_pick_batches_train_covers_rare_predicted_classes_and_keywords():
    b = pick_batches(_corpus(), n_test=40, n_train=80, seed=1)
    c = _corpus().set_index("job_id")
    tr = c.loc[b[b["batch"] == "train"]["job_id"]]
    assert (tr["predicted_category"] == "Embedded & IoT").sum() >= 8
    assert tr["description"].str.contains("cisco").sum() >= 5     # groupe "reseaux" repere par mots-cles


def test_pick_batches_not_enough_data():
    with pytest.raises(ValueError):
        pick_batches(_corpus(50), n_test=40, n_train=80)


def test_write_batches_blind_shared_and_no_overwrite(tmp_path):
    b = pick_batches(_corpus(), n_test=40, n_train=80, seed=1)
    sizes = write_batches(b, out_dir=tmp_path, seed=1)
    assert sizes[3] == sizes[4] and abs(sizes[3] - sizes[1] - N_SHARED) <= 1
    assert sum(sizes.values()) == 120 + N_SHARED
    f = pd.read_csv(tmp_path / "annotation_M1.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")
    assert list(f.columns) == ["job_id", "title", "description", "category", "notes"]
    assert (f["category"] == "").all()                            # ni label ni prediction visibles
    plan = pd.read_csv(tmp_path / "batch_plan.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")
    assert (plan["shared"] == "True").sum() == N_SHARED
    assert set(plan.loc[plan["shared"] == "True", "members"]) == {"M3 M4"}
    with pytest.raises(FileExistsError):
        write_batches(b, out_dir=tmp_path)