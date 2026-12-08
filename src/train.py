"""DA-2 — Model training.

Trains baseline models (Logistic Regression, Random Forest, XGBoost, LightGBM)
on the cleaned Telco data, compares them on a stratified 80/20 hold-out, tunes
the best model with GridSearchCV, and saves the final pipeline + metrics.

Outputs:
- models/churn_model.pkl  (full sklearn Pipeline: preprocessing + model)
- reports/metrics.json    (per-model metrics + tuned-model details)
- reports/figures/        (confusion matrix, ROC curves — also made in notebooks)

Usage: python -m src.train  (run from the project root)
"""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.preprocess import (
    CATEGORICAL_FEATURES, NUMERIC_FEATURES, PROCESSED_PATH, TARGET,
)

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "churn_model.pkl"
METRICS_PATH = ROOT / "reports" / "metrics.json"

RANDOM_STATE = 42


def build_preprocessor() -> ColumnTransformer:
    """One-hot encode categoricals, scale numerics. Binary 0/1 columns pass through."""
    binary_cols = [
        "SeniorCitizen", "Partner", "Dependents", "PhoneService", "MultipleLines",
        "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
        "StreamingTV", "StreamingMovies", "PaperlessBilling",
    ]
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ("bin", "passthrough", binary_cols),
    ])


def evaluate(y_true, y_pred, y_proba) -> dict:
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_true, y_proba), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def get_models():
    """Baseline models. class_weight='balanced' handles the ~26% churn rate."""
    try:
        from xgboost import XGBClassifier
        xgb = XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.9, eval_metric="logloss",
            random_state=RANDOM_STATE, n_jobs=2,
        )
    except Exception:  # pragma: no cover - XGBoost optional
        xgb = None
    try:
        from lightgbm import LGBMClassifier
        lgbm = LGBMClassifier(
            n_estimators=300, max_depth=-1, learning_rate=0.05,
            class_weight="balanced", random_state=RANDOM_STATE, n_jobs=2, verbose=-1,
        )
    except Exception:  # pragma: no cover - LightGBM optional
        lgbm = None
    models = {
        "logistic_regression": Pipeline([
            ("prep", build_preprocessor()),
            ("model", LogisticRegression(max_iter=1000, class_weight="balanced",
                                         random_state=RANDOM_STATE)),
        ]),
        "random_forest": Pipeline([
            ("prep", build_preprocessor()),
            ("model", RandomForestClassifier(
                n_estimators=300, max_depth=None, min_samples_leaf=2,
                class_weight="balanced", random_state=RANDOM_STATE, n_jobs=2)),
        ]),
    }
    if xgb is not None:
        models["xgboost"] = Pipeline([("prep", build_preprocessor()), ("model", xgb)])
    if lgbm is not None:
        models["lightgbm"] = Pipeline([("prep", build_preprocessor()), ("model", lgbm)])
    return models


def main() -> dict:
    df = pd.read_csv(PROCESSED_PATH)
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)
    print(f"Train: {len(X_train)}  Test: {len(X_test)}  "
          f"Train churn rate: {y_train.mean():.3f}")

    results = {}
    fitted = {}
    for name, pipe in get_models().items():
        pipe.fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(int)
        results[name] = evaluate(y_test, pred, proba)
        fitted[name] = pipe
        print(f"{name:20s} ROC-AUC {results[name]['roc_auc']:.4f}  "
              f"F1 {results[name]['f1']:.4f}  Recall {results[name]['recall']:.4f}")

    # Tune the best model (by ROC-AUC) with GridSearchCV.
    best_name = max(results, key=lambda k: results[k]["roc_auc"])
    print(f"Best baseline: {best_name} (ROC-AUC {results[best_name]['roc_auc']:.4f})")
    tuned = None
    if best_name == "xgboost":
        param_grid = {
            "model__max_depth": [3, 4, 6],
            "model__learning_rate": [0.03, 0.05, 0.1],
            "model__n_estimators": [200, 300],
            "model__subsample": [0.8, 0.9],
        }
    elif best_name == "lightgbm":
        param_grid = {
            "model__num_leaves": [15, 31, 63],
            "model__learning_rate": [0.03, 0.05, 0.1],
            "model__n_estimators": [200, 300],
            "model__min_child_samples": [10, 20],
        }
    elif best_name == "random_forest":
        param_grid = {
            "model__n_estimators": [300, 500],
            "model__max_depth": [None, 12, 20],
            "model__min_samples_leaf": [1, 2, 4],
        }
    else:
        param_grid = {"model__C": [0.1, 1.0, 10.0]}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    search = GridSearchCV(fitted[best_name], param_grid, cv=cv,
                          scoring="roc_auc", n_jobs=2)
    search.fit(X_train, y_train)
    tuned = search.best_estimator_
    proba = tuned.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    results["tuned_" + best_name] = evaluate(y_test, pred, proba)
    print(f"Tuned {best_name}: best params {search.best_params_}")
    print(f"Tuned ROC-AUC {results['tuned_' + best_name]['roc_auc']:.4f}  "
          f"F1 {results['tuned_' + best_name]['f1']:.4f}  "
          f"Recall {results['tuned_' + best_name]['recall']:.4f}")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(tuned, MODEL_PATH)
    print(f"Saved final model -> {MODEL_PATH}")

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
    print(f"Saved metrics -> {METRICS_PATH}")
    return metrics


if __name__ == "__main__":
    main()
