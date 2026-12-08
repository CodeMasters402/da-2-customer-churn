"""DA-2 — Prediction helpers used by the Streamlit app and the tests.

Loads models/churn_model.pkl once and exposes:
- predict_one(customer: dict) -> (probability, risk_label, top_drivers)
- predict_batch(df: DataFrame) -> DataFrame with churn_probability + predicted_churn
- top_shap_drivers(row, n=3) -> list of (feature, shap_value) for one customer
"""

from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "churn_model.pkl"

REQUIRED_COLUMNS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges",
]

_model = None


def load_model():
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model not found at {MODEL_PATH}. Run `python -m src.train` first.")
        _model = joblib.load(MODEL_PATH)
    return _model


def risk_label(probability: float) -> str:
    if probability < 0.30:
        return "Low"
    if probability < 0.60:
        return "Medium"
    return "High"


def predict_one(customer: dict) -> dict:
    """Predict churn probability for a single customer dict."""
    model = load_model()
    row = pd.DataFrame([customer])
    missing = [c for c in REQUIRED_COLUMNS if c not in row.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    proba = float(model.predict_proba(row[REQUIRED_COLUMNS])[:, 1][0])
    return {
        "churn_probability": round(proba, 4),
        "predicted_churn": int(proba >= 0.5),
        "risk": risk_label(proba),
        "top_drivers": top_shap_drivers(row.iloc[0], n=3),
    }


def predict_batch(df: pd.DataFrame) -> pd.DataFrame:
    """Score a whole dataframe; raises ValueError listing any missing columns."""
    model = load_model()
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    out = df.copy()
    out["churn_probability"] = model.predict_proba(df[REQUIRED_COLUMNS])[:, 1].round(4)
    out["predicted_churn"] = (out["churn_probability"] >= 0.5).astype(int)
    out["risk"] = out["churn_probability"].apply(risk_label)
    return out


def top_shap_drivers(row: pd.Series, n: int = 3) -> list:
    """Top n features pushing this customer's prediction up/down (SHAP values).

    Falls back to an empty list if SHAP is unavailable (e.g. in a minimal env).
    """
    try:
        import shap
        model = load_model()
        prep = model.named_steps["prep"]
        est = model.named_steps["model"]
        X_row = pd.DataFrame([row])[REQUIRED_COLUMNS]
        X_t = prep.transform(X_row)
        feature_names = prep.get_feature_names_out()
        explainer = shap.TreeExplainer(est) if hasattr(est, "tree_") or \
            est.__class__.__name__ in ("XGBClassifier", "LGBMClassifier",
                                       "RandomForestClassifier") else shap.Explainer(est, X_t)
        sv = explainer.shap_values(X_t) if hasattr(explainer, "shap_values") else explainer(X_t).values
        if isinstance(sv, list):  # binary classifier returns one array per class
            sv = sv[1]
        import numpy as np
        sv = np.asarray(sv).reshape(-1)
        order = sv.argsort()[::-1][:n]
        return [(str(feature_names[i]), round(float(sv[i]), 4)) for i in order]
    except Exception:
        return []
