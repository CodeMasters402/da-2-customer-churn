"""DA-2 — Streamlit page: EDA (6 key charts, contract-type filter)."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

st.set_page_config(page_title="EDA", page_icon="📊", layout="wide")
st.title("📊 Data Insights — Exploratory Analysis")

sns.set_theme(style="whitegrid", palette="deep")


@st.cache_data
def get_data():
    return pd.read_csv("data/processed/telco_clean.csv")


df = get_data()

contract = st.selectbox(
    "Filter charts by contract type (applies to the tenure and charges charts):",
    ["All contracts", "Month-to-month", "One year", "Two year"],
)
view = df if contract == "All contracts" else df[df["Contract"] == contract]
st.caption(f"Showing {len(view):,} of {len(df):,} customers.")

col1, col2 = st.columns(2)
with col1:
    st.subheader("Overall churn rate")
    fig, ax = plt.subplots()
    sns.countplot(data=df, x="Churn", ax=ax)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Stayed", "Churned"])
    ax.set_title("26.5% of customers churn")
    st.pyplot(fig)
    st.write("**What this shows:** about 1 in 4 customers churn — the target is imbalanced, so recall and ROC-AUC matter more than accuracy.")

with col2:
    st.subheader("Churn rate by contract type")
    t = df.groupby("Contract")["Churn"].mean().reindex(["Month-to-month", "One year", "Two year"])
    fig, ax = plt.subplots()
    sns.barplot(x=t.index, y=t.values, ax=ax)
    ax.set_ylabel("Churn rate")
    ax.set_title("Month-to-month 42.6% vs two-year 2.8%")
    st.pyplot(fig)
    st.write("**What this shows:** contract type is the single strongest churn signal.")

col1, col2 = st.columns(2)
with col1:
    st.subheader("Churn rate by tenure group")
    v = view.copy()
    v["tenure_group"] = pd.cut(v["tenure"], bins=[0, 12, 24, 48, 72], labels=["0-12", "13-24", "25-48", "49+"])
    t = v.groupby("tenure_group", observed=True)["Churn"].mean()
    fig, ax = plt.subplots()
    sns.barplot(x=t.index, y=t.values, ax=ax)
    ax.set_ylabel("Churn rate")
    ax.set_title(f"Tenure groups — {contract}")
    st.pyplot(fig)
    st.write("**What this shows:** churn is highest in the first year (~48%) and falls the longer a customer stays.")

with col2:
    st.subheader("Churn rate by internet service")
    t = df.groupby("InternetService")["Churn"].mean().sort_values(ascending=False)
    fig, ax = plt.subplots()
    sns.barplot(x=t.index, y=t.values, ax=ax)
    ax.set_ylabel("Churn rate")
    ax.set_title("Fibre 41.8% vs DSL 18.9% vs no internet 7.2%")
    st.pyplot(fig)
    st.write("**What this shows:** fibre-optic customers churn far more than DSL or no-internet customers.")

col1, col2 = st.columns(2)
with col1:
    st.subheader("Monthly charges: churned vs stayed")
    fig, ax = plt.subplots()
    sns.histplot(data=view, x="MonthlyCharges", hue="Churn", kde=True, bins=30, ax=ax,
                 palette={0: "#4C72B0", 1: "#DD8452"})
    ax.set_title(f"Monthly charges — {contract}")
    st.pyplot(fig)
    st.write("**What this shows:** churned customers pay more on average ($74.60 vs $61.39/month).")

with col2:
    st.subheader("Correlation heatmap (numeric columns)")
    num = df[["tenure", "MonthlyCharges", "TotalCharges", "Churn"]]
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(num.corr(), annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
    ax.set_title("Tenure ↔ churn −0.35; tenure ↔ total charges +0.83")
    st.pyplot(fig)
    st.write("**What this shows:** tenure correlates negatively with churn and strongly with total charges — the model must not treat them as independent signals.")
