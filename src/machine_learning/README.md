# Module Machine Learning – Classification des annonces PFE (SkillMap TN)

Module du **Membre 3 (M3)** : il classe automatiquement chaque annonce de PFE
dans l'une des 6 catégories de SkillMap TN, et met ce classifieur à disposition
de l'agent (`tools.py`) et de l'interface Streamlit.

---

## 1. Objectif

Entrée : le titre + la description d'une annonce de PFE.
Sortie : une catégorie parmi 6, avec un score de confiance.

| Catégorie | Contenu typique |
|---|---|
| Data & BI | analyse de données, Power BI, modèles de ML/IA entraînés sur des données |
| Software Development | applications web/mobile, API, ERP, intégration d'IA/LLM/agents dans une application |
| Systems & Networks | réseaux, SD-WAN, VLAN, administration système, virtualisation, supervision d'infrastructure |
| Cloud / DevOps / Cybersecurity | cloud, CI/CD, Kubernetes, IaC, DevSecOps, SOC, sécurité |
| Embedded & IoT | microcontrôleurs, firmware, capteurs IoT, robotique matérielle, SCADA industriel |
| Non-IT | finance, marketing, RH, qualité, audit… sans livrable informatique |

---

## 2. Méthode (en résumé)

1. **Représentation du texte** : TF-IDF (unigrammes + bigrammes, stop-words FR + EN,
   `sublinear_tf`, `min_df=2`, `max_df=0.9`).
2. **Trois modèles comparés** : Naive Bayes multinomial, Régression logistique
   (`class_weight="balanced"`), SVM linéaire (`class_weight="balanced"`),
   plus une **baseline** « classe majoritaire ».
3. **Évaluation sérieuse** :
   - validation croisée répétée (5 plis × 3) avec prédictions out-of-fold ;
   - intervalle de confiance à 95 % par bootstrap ;
   - **jeu de test séparé** (100 annonces tirées au hasard, jamais utilisées
     pour entraîner ni pour choisir le modèle).
4. **Modèle déployé** : SVM linéaire, ré-entraîné à la fin sur train + test.

Le **score de confiance** est un score *relatif* (softmax des marges du SVM).
Il n'est **pas** une probabilité calibrée : il sert à repérer les cas incertains
(avertissement si < 0,40), pas à mesurer une vraie probabilité.

---

## 3. Fichiers et rôles

### Code (`src/machine_learning/`)

| Fichier | Rôle |
|---|---|
| `config.py` | Constantes communes : chemins, `SEED=42`, liste des 6 catégories, `normalize_label` |
| `train.py` | Entraîne et compare les modèles, sauvegarde `artifacts/best_model.joblib`. Options : `--model {naive_bayes,logistic_regression,linear_svm}`, `--with-test` (ajoute le jeu de test pour le modèle final) |
| `evaluate.py` | Validation croisée répétée, rapport par classe, IC bootstrap, matrice de confusion, `errors_oof.csv` |
| `evaluate_holdout.py` | Entraîne sur le train, évalue sur le jeu de test jamais vu : `holdout_summary.json`, `holdout_comparison.csv`, `holdout_report.txt`, `holdout_confusion.csv/.png`, `holdout_errors.csv` |
| `classifier.py` | **Interface utilisée par l'agent** : `classify_jobs(jobs)` → `[{"job_id", "category", "confidence"}]`. Charge le modèle une seule fois, valide les entrées, lève `ModelNotFoundError` si le modèle manque |
| `predict_corpus.py` | Classe tout le corpus nettoyé → `data/processed/classified_jobs.csv`, et génère `annotation_queue.csv` (file d'annotation triée par confiance croissante) |
| `make_batches.py` | Génère les lots d'annotation du 1er tour (100 annonces de TEST aléatoires + 200 annonces de TRAIN ciblées) et `batch_plan.csv` |
| `make_round2.py` | Génère le 2e tour d'annotation (150 annonces de TRAIN ciblées, surtout Systems & Networks et zones d'incertitude) et `batch_plan_round2.csv` |
| `merge_labels.py` | Fusionne les fichiers annotés dans `labels.csv` (train) et `test_labels.csv` (test), avec sauvegarde, détection des labels vides/invalides/conflictuels et contrôle de fuite de données. Options : `--pattern`, `--plan` |
| `apply_labels.py` | Script historique : labels des 110 premières annonces |

### Intégration

| Fichier | Rôle |
|---|---|
| `src/agents/tools.py` | L'outil `classify_jobs` de l'agent appelle le vrai modèle. Si le modèle est absent : repli sur le classifieur *mock* avec un avertissement (`SKILLMAP_STRICT_ML=1` pour lever une erreur à la place) |
| `app/ml_classification.py` | Page Streamlit : classer une annonce, voir l'évaluation (holdout + validation croisée), explorer les données, erreurs et termes les plus importants |

### Tests (`tests/`)

`test_classifier.py`, `test_predict_corpus.py`, `test_make_batches.py`,
`test_holdout.py`, `test_round2.py` (+ tests existants du projet).

### Données (`data/`)

| Fichier | Contenu |
|---|---|
| `data/annotated/labels.csv` | Annonces étiquetées pour l'**entraînement** |
| `data/annotated/test_labels.csv` | Annonces étiquetées du **jeu de test** (jamais mélangé au train) |
| `data/annotated/annotation_queue.csv` | Annonces non étiquetées, triées par confiance croissante |
| `data/annotated/batch_plan*.csv` | Plan : quelle annonce est en train ou en test |
| `data/processed/classified_jobs.csv` | Corpus classé (catégorie prédite + confiance) |
| `data/processed/ml_reports/` | Tous les rapports d'évaluation |
| `src/machine_learning/artifacts/best_model.joblib` | Modèle entraîné (**ignoré par git** : chaque membre doit lancer `train`) |

---

## 4. Étapes réalisées

1. **Premier modèle** sur 110 annonces étiquetées : macro-F1 ≈ 0,69, jeu de test trop petit (22).
2. **Branchement dans le projet** : `classifier.py`, remplacement du mock dans `tools.py`, page Streamlit.
3. **Augmentation du corpus** : collecte de 3 210 annonces (source unique : pfebooks).
4. **Annotation, tour 1** : 300 annonces (100 test aléatoires + 200 train ciblées), étiquetées sans voir les prédictions du modèle.
5. **Évaluation honnête** : jeu de test séparé, sélection du modèle uniquement par validation croisée sur le train.
6. **Analyse des erreurs** : 20 erreurs sur le test, dont 11 sur des annonces déjà jugées ambiguës. Le jeu de test n'a **pas** été ré-étiqueté après avoir vu les erreurs.
7. **Annotation, tour 2** : 150 annonces ciblées pour la classe la plus faible (Systems & Networks).
8. **Ré-entraînement final** (SVM sur train + test) et classification du corpus complet.

---

## 5. Comment reproduire

Depuis la racine du projet (PowerShell, **une commande par ligne**) :

```powershell
# 1. Entraîner le modèle (obligatoire : le .joblib n'est pas dans git)
python -m src.machine_learning.train --model linear_svm --with-test

# 2. Évaluer
python -m src.machine_learning.evaluate
python -m src.machine_learning.evaluate_holdout

# 3. Classer le corpus
python -m src.machine_learning.predict_corpus

# 4. Interface Streamlit
streamlit run app/ml_classification.py

# 5. Tests
python -m pytest tests -q
```

### Ajouter de nouvelles annotations

```powershell
python -m src.machine_learning.make_round2
# remplir la colonne "category" de data/annotated/annotation_round2.csv
python -m src.machine_learning.merge_labels --pattern annotation_round2.csv --plan batch_plan_round2.csv
python -m src.machine_learning.train --model linear_svm
python -m src.machine_learning.evaluate_holdout
python -m src.machine_learning.train --model linear_svm --with-test
```

### Utilisation dans le code

```python
from src.machine_learning.classifier import classify_jobs

classify_jobs([{"job_id": "1", "title": "Dashboard Power BI", "description": "..."}])
# [{"job_id": "1", "category": "Data & BI", "confidence": 0.62}]
```

---

## 6. Résultats

Corpus étiqueté : **560 annonces** (460 train + 100 test).

| Mesure | Résultat |
|---|---|
| Validation croisée répétée (SVM), macro-F1 | 0,715 (IC95 % bootstrap sur les prédictions out-of-fold : [0,672 ; 0,758]) |
| **Jeu de test (100 annonces jamais vues)**, SVM | accuracy 0,82 – macro-F1 0,757 |
| Jeu de test, régression logistique | accuracy 0,81 – macro-F1 0,770 |
| Baseline « classe majoritaire » | accuracy 0,35 – macro-F1 0,086 |

Avant le 2e tour d'annotation, le macro-F1 sur le test était de 0,695 et le rappel de
Systems & Networks de 0,25 ; il est ensuite passé à 0,75.

---

## 7. Limites (à mentionner dans le rapport)

- **Labels produits par un LLM** (Claude), à l'aveugle des prédictions du modèle, avec vérification humaine seulement par sondage. Ce ne sont pas des labels d'experts.
- **Source unique** (pfebooks) : ce sont des *sujets de PFE*, pas des offres d'emploi. Le modèle n'est pas garanti sur d'autres types d'annonces.
- **Classes rares** : Systems & Networks (28 annonces d'entraînement, 4 dans le test) et Embedded & IoT (6 dans le test). Leurs scores sont instables ; le rappel en validation croisée de Systems & Networks reste faible (≈ 0,36), souvent confondu avec Cloud / DevOps.
- **Frontières floues** entre Software ↔ Data & BI et Systems & Networks ↔ Cloud : beaucoup d'erreurs sont de vraies ambiguïtés.
- **Intervalles de confiance larges** (≈ ±0,12 sur le test) : les différences entre modèles proches ne sont pas significatives.
- **Score de confiance non calibré** (voir §2).
- Les annonces du 2e tour sont ciblées : elles améliorent le modèle mais ne représentent pas la distribution réelle du corpus.
- Le modèle final est entraîné aussi sur le test : ses scores sur ce test ne sont plus honnêtes, il faut utiliser ceux de `evaluate_holdout`.

---

## 8. Pistes d'amélioration

- Annoter davantage d'annonces Systems & Networks et Embedded & IoT, et agrandir le jeu de test.
- Faire relire une partie des labels par un humain (et calculer l'accord).
- Ajouter une seconde source d'annonces (offres d'emploi) pour tester la généralisation.
- Calibrer le score de confiance.
- Tester des embeddings de phrases (modèle multilingue) à la place du TF-IDF.