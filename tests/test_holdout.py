"""Tests de merge_labels.py et evaluate_holdout.py (donnees synthetiques)."""
import pandas as pd
import pytest

from src.machine_learning.evaluate_holdout import run_holdout
from src.machine_learning.merge_labels import merge

SEEDS = {
    "Data & BI": "data analyst power bi sql tableau reporting",
    "Software Development": "developpeur java spring react api backend",
    "Cloud / DevOps / Cybersecurity": "devops docker kubernetes aws terraform pentest",
    "Non-IT": "marketing community management reseaux sociaux contenu",
}


def _rows(prefix, n, cats=SEEDS):
    return [{"job_id": f"{prefix}{c[:2]}{i}", "title": c.split()[0], "description": f"{t} variante {i}", "category": c}
            for c, t in cats.items() for i in range(n)]


def _setup(tmp_path, n_ann=12, n_test=6):
    train_rows, test_rows = _rows("a", n_ann), _rows("b", n_test)
    ann = pd.DataFrame(train_rows + test_rows)
    ann.iloc[:len(ann) // 2].to_csv(tmp_path / "annotation_M1.csv", index=False)
    ann.iloc[len(ann) // 2:].to_csv(tmp_path / "annotation_M2.csv", index=False)
    plan = pd.DataFrame({"job_id": ann["job_id"], "batch": ["train"] * len(train_rows) + ["test"] * len(test_rows)})
    plan.to_csv(tmp_path / "plan.csv", index=False)
    pd.DataFrame(_rows("old", 3)).to_csv(tmp_path / "labels.csv", index=False)
    return dict(ann_dir=tmp_path, labels_file=tmp_path / "labels.csv", test_file=tmp_path / "test.csv",
                plan_file=tmp_path / "plan.csv")


def test_merge_splits_train_and_test_without_leak(tmp_path):
    kw = _setup(tmp_path)
    r = merge(**kw)
    labels = pd.read_csv(kw["labels_file"], dtype=str)
    test = pd.read_csv(kw["test_file"], dtype=str, encoding="utf-8-sig")
    assert r["added_train"] == 48 and r["added_test"] == 24 and len(labels) == 12 + 48
    assert not set(labels["job_id"]) & set(test["job_id"])
    assert list(test.columns) == ["job_id", "title", "description", "category"]


def test_merge_is_idempotent(tmp_path):
    kw = _setup(tmp_path)
    merge(**kw)
    r = merge(**kw)
    assert r["added_train"] == 0 and r["added_test"] == 0
    assert len(pd.read_csv(kw["labels_file"])) == 60


def test_merge_reports_invalid_empty_and_conflicts(tmp_path):
    kw = _setup(tmp_path)
    m1 = pd.read_csv(tmp_path / "annotation_M1.csv", dtype=str)
    m1.loc[0, "category"] = "n'importe quoi"
    m1.loc[1, "category"] = ""
    m1.to_csv(tmp_path / "annotation_M1.csv", index=False)
    dup = pd.DataFrame([{"job_id": "aSo0", "title": "t", "description": "d", "category": "Non-IT"}])
    dup.to_csv(tmp_path / "annotation_M3.csv", index=False)       # contredit l'etiquette de M1
    r = merge(**kw)
    assert r["empty"] == 1 and r["invalid"] == ["n'importe quoi"]
    assert r["conflicts"] == ["aSo0"]
    assert r["added_train"] == 45                                 # 48 - vide - invalide - conflit


def test_holdout_runs_and_writes_reports(tmp_path):
    kw = _setup(tmp_path)
    merge(**kw)
    summary, comp, report, err = run_holdout(kw["labels_file"], kw["test_file"], tmp_path / "rep")
    assert summary["n_test"] == 24 and 0 <= summary["test_macro_f1"] <= 1
    assert set(comp["model"]) == {"baseline_majorite", "naive_bayes", "logistic_regression", "linear_svm"}
    assert comp["chosen"].sum() == 1
    assert (tmp_path / "rep" / "holdout_summary.json").exists()


def test_holdout_detects_leak(tmp_path):
    kw = _setup(tmp_path)
    merge(**kw)
    test = pd.read_csv(kw["test_file"], dtype=str, encoding="utf-8-sig")
    leak = pd.concat([pd.read_csv(kw["labels_file"], dtype=str), test.head(1)])
    leak.to_csv(kw["labels_file"], index=False)
    with pytest.raises(RuntimeError):
        run_holdout(kw["labels_file"], kw["test_file"], tmp_path / "rep")