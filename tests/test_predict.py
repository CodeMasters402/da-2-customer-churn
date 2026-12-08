"""DA-2 tests: preprocessing, prediction helpers, model artifact.

Run from the project root:  ./venv/bin/python -m pytest tests/ -q
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.predict import REQUIRED_COLUMNS, load_model, predict_batch, predict_one, risk_label
from src.preprocess import clean, load_raw

SAMPLE_CUSTOMER = {
    "gender": "Female", "SeniorCitizen": 0, "Partner": 1, "Dependents": 0,
    "tenure": 1, "PhoneService": 1, "MultipleLines": 0,
    "InternetService": "Fiber optic", "OnlineSecurity": 0, "OnlineBackup": 0,
    "DeviceProtection": 0, "TechSupport": 0, "StreamingTV": 0,
    "StreamingMovies": 0, "Contract": "Month-to-month", "PaperlessBilling": 1,
    "PaymentMethod": "Electronic check", "MonthlyCharges": 86.05, "TotalCharges": 86.05,
}


def test_clean_output_shape_and_no_nulls():
    df = clean(load_raw())
    assert len(df) == 7010
    assert df["Churn"].isin([0, 1]).all()
    assert int(df.isna().sum().sum()) == 0
    assert "customerID" not in df.columns


def test_clean_total_charges_numeric():
    df = clean(load_raw())
    assert pd.api.types.is_numeric_dtype(df["TotalCharges"])
    assert df["TotalCharges"].min() > 0


def test_model_file_exists_and_loads():
    assert (ROOT / "models" / "churn_model.pkl").exists()
    model = load_model()
    assert hasattr(model, "predict_proba")


def test_predict_one_returns_probability_in_range():
    out = predict_one(SAMPLE_CUSTOMER)
    assert 0.0 <= out["churn_probability"] <= 1.0
    assert out["risk"] in ("Low", "Medium", "High")
    assert out["predicted_churn"] in (0, 1)
    # A 1-month, fibre, month-to-month customer with no services is high risk.
    assert out["churn_probability"] > 0.5


def test_predict_one_missing_column_raises():
    bad = {k: v for k, v in SAMPLE_CUSTOMER.items() if k != "tenure"}
    with pytest.raises(ValueError, match="Missing columns"):
        predict_one(bad)


def test_predict_batch_shape_and_columns():
    df = pd.read_csv(ROOT / "data" / "processed" / "telco_clean.csv").head(50)
    out = predict_batch(df.drop(columns=["Churn"]))
    assert len(out) == 50
    assert "churn_probability" in out.columns
    assert "predicted_churn" in out.columns
    assert out["churn_probability"].between(0, 1).all()


def test_predict_batch_missing_column_raises():
    df = pd.read_csv(ROOT / "data" / "processed" / "telco_clean.csv").head(5)
    with pytest.raises(ValueError, match="Missing columns"):
        predict_batch(df.drop(columns=["Churn", "Contract"]))


def test_risk_label_bands():
    assert risk_label(0.10) == "Low"
    assert risk_label(0.45) == "Medium"
    assert risk_label(0.85) == "High"


def test_required_columns_complete():
    df = pd.read_csv(ROOT / "data" / "processed" / "telco_clean.csv")
    assert set(REQUIRED_COLUMNS).issubset(df.columns)
