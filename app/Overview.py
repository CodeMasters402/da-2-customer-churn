"""DA-2 — Streamlit app: Overview (home page).

Run from the project root:  ./venv/bin/streamlit run app/streamlit_app.py
"""
import json
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

ROOT = Path(__file__).resolve().parent.parent
METRICS_PATH = ROOT / "reports" / "metrics.json"

st.set_page_config(page_title="Telco Churn — Overview", page_icon="📉", layout="wide")

st.title("📉 Telco Customer Churn — Analysis & Prediction")
st.write(
    "Why do telecom customers cancel, who will cancel next, and what should the "
    "company do about it? This app presents the full analysis: exploratory data "
    "analysis, a machine-learning model that predicts churn, SHAP explanations of "
    "every prediction, and a quantified retention plan."
)

metrics = json.loads(METRICS_PATH.read_text())
best = metrics["models"]["tuned_" + metrics["best_baseline"]]

col1, col2, col3, col4 = st.columns(4)
col1.metric("Customers analysed", "7,010")
col2.metric("Churn rate", "26.5%")
col3.metric("Revenue at risk / month", "$182,976")
col4.metric("Model ROC-AUC (test)", f"{best['roc_auc']:.3f}")

st.divider()

st.subheader("What the data says")
st.write(
    "- **Contract type dominates:** month-to-month customers churn at 42.6%, "
    "two-year contracts at 2.8%.\n"
    "- **The first year is critical:** customers in months 0–12 churn at 47.6%.\n"
    "- **Fibre + electronic check + no tech support** is the highest-risk combination.\n"
    "- **Churners pay more:** $74.60/month on average vs $61.39 for customers who stay.\n"
    "- **Services bind customers:** among internet customers, churn falls from 52% "
    "with no add-ons to 5% with all six."
)

st.subheader("What the model does")
st.write(
    f"The final model is a tuned {metrics['best_baseline'].replace('_', ' ')} "
    f"(ROC-AUC {best['roc_auc']:.3f}, recall {best['recall']:.3f} for churners on the "
    "held-out test set). It ranks every customer by churn probability so the "
    "retention team can act on the riskiest first. Every prediction is explained "
    "with SHAP — see the *SHAP explainability* page."
)

st.subheader("What the business should do")
st.write(
    "Three quantified retention actions are worth an expected **$738,634/year** in "
    "net saving — see the *Business recommendations* page. The single biggest lever "
    "is moving high-risk month-to-month customers onto 12-month contracts."
)

st.divider()
st.caption(
    "Dataset: Telco Customer Churn (IBM, Kaggle `blastchar/telco-customer-churn`), "
    "7,043 customers. Method: cleaning → EDA → statistics → segmentation → "
    "modelling → SHAP → business case. Built by Muhammad Farhan Younas (CodeMasters)."
)
