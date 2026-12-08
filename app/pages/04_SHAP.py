"""DA-2 — Streamlit page: SHAP explainability."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.predict import REQUIRED_COLUMNS, load_model, top_shap_drivers

st.set_page_config(page_title="SHAP explainability", page_icon="🔍", layout="wide")
st.title("🔍 SHAP Explainability — Why the Model Predicts Churn")

ROOT = Path(__file__).resolve().parent.parent.parent
st.write(
    "SHAP values show how much each feature pushes a prediction toward churn "
    "(positive) or away from it (negative). The model is a tuned logistic "
    "regression, so SHAP values are exact for it."
)

st.subheader("Global drivers — what matters most overall")
st.image(str(ROOT / "reports" / "figures" / "04_shap_importance.png"),
         caption="Top 12 drivers by mean |SHAP value| on the test set. Tenure dominates.")
st.image(str(ROOT / "reports" / "figures" / "04_shap_beeswarm.png"),
         caption="Each dot is one customer: red = high feature value, blue = low. "
                 "Short tenure and fibre push toward churn; long tenure pushes away.")

st.divider()
st.subheader("Explain one customer")
st.write("Pick a real customer from the test set and see the top features behind their prediction.")

import pandas as pd  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from src.preprocess import PROCESSED_PATH, TARGET  # noqa: E402


@st.cache_data
def get_test():
    df = pd.read_csv(PROCESSED_PATH)
    _, X_test, _, y_test = train_test_split(
        df.drop(columns=[TARGET]), df[TARGET], test_size=0.20,
        stratify=df[TARGET], random_state=42)
    return X_test.reset_index(drop=True), y_test.reset_index(drop=True)


X_test, y_test = get_test()
idx = st.slider("Customer (test-set row)", 0, len(X_test) - 1, 0)
row = X_test.iloc[idx]
actual = "Churned" if int(y_test.iloc[idx]) == 1 else "Stayed"

model = load_model()
proba = float(model.predict_proba(pd.DataFrame([row])[REQUIRED_COLUMNS])[:, 1][0])
col1, col2, col3 = st.columns(3)
col1.metric("Churn probability", f"{proba:.1%}")
col2.metric("Risk", "High" if proba >= 0.6 else ("Medium" if proba >= 0.3 else "Low"))
col3.metric("Actually", actual)
st.write("**Customer:** " + ", ".join(
    f"{k}={row[k]}" for k in
    ["gender", "tenure", "Contract", "InternetService", "MonthlyCharges", "PaymentMethod"]))

drivers = top_shap_drivers(row, n=5)
if drivers:
    d = pd.DataFrame(drivers, columns=["Feature", "SHAP value"]).set_index("Feature")
    st.bar_chart(d, horizontal=True)
    st.write("Positive values push toward churn; negative values push away from it.")
else:
    st.info("SHAP drivers could not be computed for this customer.")
