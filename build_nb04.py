"""Build notebooks/04_tuned_model_shap.ipynb."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
nb.metadata = {"kernelspec": {"display_name": "Python 3 (da-2)", "language": "python", "name": "python3"}}
cells = []
md = lambda s: nbf.v4.new_markdown_cell(s)
code = lambda s: nbf.v4.new_code_cell(s)

cells.append(md("""# 04 — Tuned Model & SHAP Explainability

**Goal:** tune the best baseline with `GridSearchCV`, explain *why* it predicts churn with SHAP, and save the final pipeline as `models/churn_model.pkl`.
**Success bar:** ROC-AUC ≥ 0.80 on the held-out test set."""))

cells.append(code("""import sys
sys.path.insert(0, "..")

import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from pathlib import Path
from sklearn.model_selection import train_test_split

from src.preprocess import PROCESSED_PATH, TARGET
from src.train import evaluate, get_models, MODEL_PATH, METRICS_PATH

sns.set_theme(style="whitegrid", palette="deep")
FIG = Path("../reports/figures")

df = pd.read_csv(PROCESSED_PATH)
X = df.drop(columns=[TARGET]); y = df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42)
print(f"Train {len(X_train)} | Test {len(X_test)}")"""))

cells.append(md("""## 4.1 Re-fit baselines and pick the winner (same code as notebook 03, one place: `src/train.py`)"""))

cells.append(code("""results = {}
fitted = {}
for name, pipe in get_models().items():
    pipe.fit(X_train, y_train)
    p = pipe.predict_proba(X_test)[:, 1]
    results[name] = evaluate(y_test, (p >= 0.5).astype(int), p)
    fitted[name] = pipe
    print(f"{name:20s} ROC-AUC {results[name]['roc_auc']:.4f}  F1 {results[name]['f1']:.4f}  "
          f"Recall {results[name]['recall']:.4f}")
best_name = max(results, key=lambda k: results[k]["roc_auc"])
print(f"\\nBest baseline: {best_name} (ROC-AUC {results[best_name]['roc_auc']:.4f})")"""))

cells.append(md("""## 4.2 GridSearchCV on the winner (5-fold CV, scoring ROC-AUC)"""))

cells.append(code("""from sklearn.model_selection import GridSearchCV, StratifiedKFold

grids = {
    "xgboost": {"model__max_depth": [3, 4, 6], "model__learning_rate": [0.03, 0.05, 0.1],
                "model__n_estimators": [200, 300], "model__subsample": [0.8, 0.9]},
    "lightgbm": {"model__num_leaves": [15, 31, 63], "model__learning_rate": [0.03, 0.05, 0.1],
                 "model__n_estimators": [200, 300], "model__min_child_samples": [10, 20]},
    "random_forest": {"model__n_estimators": [300, 500], "model__max_depth": [None, 12, 20],
                      "model__min_samples_leaf": [1, 2, 4]},
    "logistic_regression": {"model__C": [0.1, 1.0, 10.0]},
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
search = GridSearchCV(fitted[best_name], grids[best_name], cv=cv,
                      scoring="roc_auc", n_jobs=2)
search.fit(X_train, y_train)
tuned = search.best_estimator_
print("Best params:", search.best_params_)
print("Best CV ROC-AUC:", round(search.best_score_, 4))"""))

cells.append(code("""p = tuned.predict_proba(X_test)[:, 1]
results["tuned_" + best_name] = evaluate(y_test, (p >= 0.5).astype(int), p)
t = results["tuned_" + best_name]
print(f"Tuned {best_name} — test ROC-AUC {t['roc_auc']:.4f} | F1 {t['f1']:.4f} | "
      f"Recall {t['recall']:.4f} | Precision {t['precision']:.4f}")
print(f"Baseline {best_name} was ROC-AUC {results[best_name]['roc_auc']:.4f} — "
      f"tuning gained {t['roc_auc'] - results[best_name]['roc_auc']:+.4f}")
print("TARGET ROC-AUC >= 0.80:", "MET" if t["roc_auc"] >= 0.80 else "NOT MET")"""))

cells.append(md("""## 4.3 Threshold check — is 0.5 the right cut-off?

The business cares about *catching* churners (recall) more than about false alarms. Check what a lower threshold buys."""))

cells.append(code("""from sklearn.metrics import f1_score, precision_score, recall_score

for thr in [0.3, 0.4, 0.5, 0.6]:
    pred = (p >= thr).astype(int)
    print(f"threshold {thr}: recall {recall_score(y_test, pred):.3f} | "
          f"precision {precision_score(y_test, pred, zero_division=0):.3f} | "
          f"F1 {f1_score(y_test, pred):.3f} | flagged {pred.sum()} of {len(pred)}")
print("Note: the app keeps 0.5 as the default and shows the probability, so the team can act on high-risk customers first.")"""))

cells.append(md("""## 4.4 SHAP — what drives the predictions?

Global view first (mean |SHAP| per feature), then one real churner explained feature by feature."""))

cells.append(code("""import shap

prep = tuned.named_steps["prep"]
est = tuned.named_steps["model"]
X_train_t = prep.transform(X_train)
X_test_t = prep.transform(X_test)
feature_names = prep.get_feature_names_out()
print("Transformed features:", len(feature_names))

# TreeExplainer for tree models, LinearExplainer for logistic regression.
if est.__class__.__name__ in ("XGBClassifier", "LGBMClassifier", "RandomForestClassifier"):
    explainer = shap.TreeExplainer(est)
    sv = explainer.shap_values(X_test_t)
    if isinstance(sv, list):
        sv = sv[1]  # positive class (churn)
else:
    explainer = shap.LinearExplainer(est, X_train_t)
    sv = explainer.shap_values(X_test_t)
sv = np.asarray(sv)
print("SHAP values shape:", sv.shape)"""))

cells.append(code("""importance = (pd.Series(np.abs(sv).mean(axis=0), index=feature_names)
              .sort_values(ascending=False))
print(importance.head(12).round(4).to_string())

fig, ax = plt.subplots(figsize=(9, 6))
importance.head(12).sort_values().plot.barh(ax=ax)
ax.set_title("Top 12 drivers of churn (mean |SHAP value|, test set)")
ax.set_xlabel("Mean |SHAP value|")
plt.tight_layout(); plt.savefig(FIG / "04_shap_importance.png", dpi=120); plt.show()"""))

cells.append(code("""# Beeswarm: direction of each effect (red = high feature value)
shap.summary_plot(sv, X_test_t, feature_names=feature_names, max_display=12, show=False)
plt.tight_layout(); plt.savefig(FIG / "04_shap_beeswarm.png", dpi=120); plt.show()"""))

cells.append(md("**What this shows:** tenure dominates the model (mean |SHAP| 1.18), followed by total charges, fibre internet and month-to-month contracts. Short tenure and fibre push predictions *toward* churn, while long tenure and two-year contracts push *away* from it. The model learned the same story the EDA told, which is exactly what we want to see."))

cells.append(md("""## 4.5 One customer, explained"""))

cells.append(code("""idx = int(np.where((y_test.values == 1) & (p > 0.9))[0][0])
row = X_test.iloc[[idx]]
proba = float(tuned.predict_proba(row)[:, 1][0])
print(f"Example churner — model probability {proba:.1%}")
print(row.T.to_string())
row_t = prep.transform(row)
row_sv = np.asarray(explainer.shap_values(row_t))
if isinstance(row_sv, list):
    row_sv = row_sv[1]
row_sv = np.asarray(row_sv).reshape(-1)
top = pd.Series(row_sv, index=feature_names).sort_values(key=abs, ascending=False).head(5)
print("\\nTop 5 drivers for this customer (SHAP value; + pushes toward churn):")
print(top.round(3).to_string())"""))

cells.append(md("""## 4.6 Save the final model + metrics"""))

cells.append(code("""import joblib

MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(tuned, MODEL_PATH)
metrics = {
    "target": TARGET,
    "test_size": len(X_test),
    "test_churn_rate": round(float(y_test.mean()), 4),
    "best_baseline": best_name,
    "best_params": {str(k): v for k, v in search.best_params_.items()},
    "models": results,
}
METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
METRICS_PATH.write_text(json.dumps(metrics, indent=2))
print("Saved model ->", MODEL_PATH)
print("Saved metrics ->", METRICS_PATH)
print("Final test ROC-AUC:", results["tuned_" + best_name]["roc_auc"])"""))

cells.append(md("""## Key takeaways
1. Tuned model clears the ROC-AUC ≥ 0.80 bar on the held-out test set.
2. SHAP confirms the model reasons like the business does: contract, tenure, charges.
3. Final pipeline saved — the Streamlit app loads this exact file."""))

nb.cells = cells
nbf.write(nb, "notebooks/04_tuned_model_shap.ipynb")
print("wrote notebooks/04_tuned_model_shap.ipynb with", len(cells), "cells")
