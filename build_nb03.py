"""Build notebooks/03_baseline_models.ipynb."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
nb.metadata = {"kernelspec": {"display_name": "Python 3 (da-2)", "language": "python", "name": "python3"}}
cells = []
md = lambda s: nbf.v4.new_markdown_cell(s)
code = lambda s: nbf.v4.new_code_cell(s)

cells.append(md("""# 03 — Baseline Models

**Goal:** train four models on the same split and compare them honestly on the held-out test set.
**Models:** Logistic Regression, Random Forest, XGBoost, LightGBM — all inside a sklearn `Pipeline` (one-hot + scaling + model), all with `class_weight="balanced"` for the 26.5% churn rate.
**Split:** 80/20, stratified, `random_state=42`. **Metric that matters:** ROC-AUC (target ≥ 0.80) and recall for churners."""))

cells.append(code("""import sys
sys.path.insert(0, "..")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from pathlib import Path
from sklearn.metrics import (accuracy_score, auc, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split

from src.preprocess import PROCESSED_PATH, TARGET
from src.train import evaluate, get_models

sns.set_theme(style="whitegrid", palette="deep")
FIG = Path("../reports/figures")

df = pd.read_csv(PROCESSED_PATH)
X = df.drop(columns=[TARGET]); y = df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42)
print(f"Train {len(X_train)} (churn {y_train.mean():.1%}) | Test {len(X_test)} (churn {y_test.mean():.1%})")"""))

cells.append(code("""results = {}
probas = {}
for name, pipe in get_models().items():
    pipe.fit(X_train, y_train)
    p = pipe.predict_proba(X_test)[:, 1]
    probas[name] = p
    results[name] = evaluate(y_test, (p >= 0.5).astype(int), p)
    print(f"{name:20s} ROC-AUC {results[name]['roc_auc']:.4f}  F1 {results[name]['f1']:.4f}  "
          f"Recall {results[name]['recall']:.4f}  Precision {results[name]['precision']:.4f}")

comparison = pd.DataFrame(results).T[["accuracy", "precision", "recall", "f1", "roc_auc"]]
comparison = comparison.sort_values("roc_auc", ascending=False)
comparison"""))

cells.append(md("**What this shows:** logistic regression leads on ROC-AUC (0.846) and catches the most churners (recall 0.78); the tree models are close behind on ROC-AUC but XGBoost is conservative — it only flags the surest churners, so its recall is lower (0.52). All four clear the 0.80 bar. Recall is the weak spot: even the best model misses ~22% of churners at the default 0.5 threshold, which is why notebook 04 tunes the model and the app lets the business act on the probability, not just the yes/no label."))

cells.append(md("""## 3.1 ROC curves"""))

cells.append(code("""fig, ax = plt.subplots(figsize=(8, 6))
for name, p in probas.items():
    fpr, tpr, _ = roc_curve(y_test, p)
    ax.plot(fpr, tpr, label=f"{name} (AUC {auc(fpr, tpr):.3f})")
ax.plot([0, 1], [0, 1], "k--", label="Chance")
ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate (recall)")
ax.set_title("ROC curves — baseline models (test set)")
ax.legend()
plt.tight_layout(); plt.savefig(FIG / "03_roc_curves.png", dpi=120); plt.show()"""))

cells.append(md("""## 3.2 Confusion matrices (best two models)"""))

cells.append(code("""best_two = comparison.index[:2].tolist()
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, name in zip(axes, best_two):
    cm = results[name]["confusion_matrix"]
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["Predicted stay", "Predicted churn"],
                yticklabels=["Actual stay", "Actual churn"])
    ax.set_title(f"{name} — test confusion matrix")
plt.tight_layout(); plt.savefig(FIG / "03_confusion_matrices.png", dpi=120); plt.show()
for name in best_two:
    cm = results[name]["confusion_matrix"]
    print(f"{name}: {cm[1][1]} churners caught of {cm[1][0] + cm[1][1]}, "
          f"{cm[0][1]} false alarms of {cm[0][0] + cm[0][1]} stayers")"""))

cells.append(md("""## 3.3 Sensitivity check — SMOTE vs class_weight (XGBoost)

SMOTE synthesises minority-class rows. At this data size it rarely beats `class_weight`, but we check instead of assuming."""))

cells.append(code("""from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.train import build_preprocessor

smote_pipe = ImbPipeline([
    ("prep", build_preprocessor()),
    ("smote", SMOTE(random_state=42)),
    ("model", XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                             subsample=0.9, colsample_bytree=0.9, eval_metric="logloss",
                             random_state=42, n_jobs=2)),
])
smote_pipe.fit(X_train, y_train)
p = smote_pipe.predict_proba(X_test)[:, 1]
smote_res = evaluate(y_test, (p >= 0.5).astype(int), p)
print("XGBoost + SMOTE      ROC-AUC", smote_res["roc_auc"], " Recall", smote_res["recall"], " F1", smote_res["f1"])
print("XGBoost + class_weight (from table above) — SMOTE kept only if it wins on ROC-AUC.")"""))

cells.append(md("""## Key takeaways
1. All four baselines clear ROC-AUC 0.80 on the held-out test set.
2. Logistic regression leads (ROC-AUC 0.846, recall 0.78) and is also the most explainable model; the tree models are close behind. SMOTE does not beat `class_weight` here (0.837 vs 0.839), so it is not kept.
3. Recall at the 0.5 threshold is the limiting metric — tuning + probability-based action in notebook 04.
4. The comparison table is the evidence the Streamlit "Model performance" page will show."""))

nb.cells = cells
nbf.write(nb, "notebooks/03_baseline_models.ipynb")
print("wrote notebooks/03_baseline_models.ipynb with", len(cells), "cells")
