"""DA-2 — Streamlit page: Churn predictor (single customer + batch CSV)."""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.predict import predict_batch, predict_one, risk_label

st.set_page_config(page_title="Churn predictor", page_icon="🔮", layout="wide")
st.title("🔮 Churn Predictor")

st.subheader("Predict one customer")
with st.form("predict_form"):
    c1, c2, c3 = st.columns(3)
    with c1:
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior = st.selectbox("Senior citizen", ["No", "Yes"])
        partner = st.selectbox("Partner", ["No", "Yes"])
        dependents = st.selectbox("Dependents", ["No", "Yes"])
        tenure = st.slider("Tenure (months)", 0, 72, 12)
        phone = st.selectbox("Phone service", ["No", "Yes"])
        multiple = st.selectbox("Multiple lines", ["No", "No phone service", "Yes"])
    with c2:
        internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
        online_sec = st.selectbox("Online security", ["No", "No internet service", "Yes"])
        online_bk = st.selectbox("Online backup", ["No", "No internet service", "Yes"])
        device = st.selectbox("Device protection", ["No", "No internet service", "Yes"])
        tech = st.selectbox("Tech support", ["No", "No internet service", "Yes"])
        stream_tv = st.selectbox("Streaming TV", ["No", "No internet service", "Yes"])
        stream_mv = st.selectbox("Streaming movies", ["No", "No internet service", "Yes"])
    with c3:
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless = st.selectbox("Paperless billing", ["No", "Yes"])
        payment = st.selectbox("Payment method", [
            "Electronic check", "Mailed check",
            "Bank transfer (automatic)", "Credit card (automatic)"])
        monthly = st.number_input("Monthly charges ($)", 0.0, 200.0, 70.0, step=1.0)
        total = st.number_input("Total charges ($)", 0.0, 10000.0, 1000.0, step=10.0)
    submitted = st.form_submit_button("Predict")

if submitted:
    def yn(v):
        return 1 if v == "Yes" else 0

    customer = {
        "gender": gender, "SeniorCitizen": yn(senior), "Partner": yn(partner),
        "Dependents": yn(dependents), "tenure": tenure, "PhoneService": yn(phone),
        "MultipleLines": 1 if multiple == "Yes" else 0,
        "InternetService": internet, "OnlineSecurity": yn(online_sec),
        "OnlineBackup": yn(online_bk), "DeviceProtection": yn(device),
        "TechSupport": yn(tech), "StreamingTV": yn(stream_tv),
        "StreamingMovies": yn(stream_mv), "Contract": contract,
        "PaperlessBilling": yn(paperless), "PaymentMethod": payment,
        "MonthlyCharges": monthly, "TotalCharges": total,
    }
    out = predict_one(customer)
    proba = out["churn_probability"]
    risk = out["risk"]
    color = {"Low": "green", "Medium": "orange", "High": "red"}[risk]
    st.markdown(f"## Churn probability: **{proba:.1%}**")
    st.markdown(f"### Risk: :{color}[{risk}]")
    st.progress(proba)
    if out["top_drivers"]:
        st.subheader("Top 3 reasons (SHAP)")
        for feat, val in out["top_drivers"]:
            direction = "pushes toward churn" if val > 0 else "pushes away from churn"
            st.write(f"- **{feat}** ({val:+.3f}) — {direction}")
    else:
        st.info("SHAP drivers unavailable for this prediction.")

st.divider()
st.subheader("Batch prediction — upload a CSV")
st.write(
    "Upload a CSV with the same columns as the Telco dataset "
    "(gender, tenure, Contract, MonthlyCharges, ...). You get a table with a churn "
    "probability per row, downloadable as CSV."
)
uploaded = st.file_uploader("Choose a CSV file", type="csv")
if uploaded is not None:
    try:
        batch = pd.read_csv(uploaded)
        scored = predict_batch(batch)
        st.success(f"Scored {len(scored):,} customers — "
                   f"{int((scored['risk'] == 'High').sum()):,} high risk.")
        st.dataframe(scored)
        st.download_button(
            "Download results as CSV",
            scored.to_csv(index=False).encode("utf-8"),
            file_name="churn_predictions.csv", mime="text/csv")
    except ValueError as e:
        st.error(f"Could not score this file: {e}")
    except Exception as e:  # noqa: BLE001 - show any other upload problem plainly
        st.error(f"Could not read this file: {e}")
