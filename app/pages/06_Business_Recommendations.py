"""DA-2 — Streamlit page: Business recommendations."""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

st.set_page_config(page_title="Business recommendations", page_icon="💡", layout="wide")
st.title("💡 Business Recommendations")

ROOT = Path(__file__).resolve().parent.parent.parent

col1, col2, col3 = st.columns(3)
col1.metric("Monthly revenue at risk", "$182,976", "40.2% of revenue")
col2.metric("Annualised revenue at risk", "$2,195,713")
col3.metric("High-risk customers", "2,337", "33.3% of base")
st.write(
    "Revenue at risk = monthly charges of customers with churn probability above 0.6, "
    "scored with the tuned model. The risk is not spread evenly — it sits in "
    "month-to-month contracts and fibre customers."
)
st.image(str(ROOT / "reports" / "figures" / "05_revenue_at_risk.png"),
         caption="Monthly revenue by churn-risk band.")

st.subheader("Three retention actions")
actions = pd.DataFrame([
    {"Action": "12-month contract discount (20% off) — high-risk month-to-month",
     "Target customers": 2302, "Revenue at risk / month ($)": 179590,
     "Expected net saving / year ($)": 323263},
    {"Action": "Free tech-support + security bundle — high-risk fibre, no support",
     "Target customers": 1611, "Revenue at risk / month ($)": 138087,
     "Expected net saving / year ($)": 224391},
    {"Action": "Proactive save-desk call — high-risk, tenure ≤ 12 months",
     "Target customers": 1324, "Revenue at risk / month ($)": 93465,
     "Expected net saving / year ($)": 190980},
])
st.dataframe(actions, use_container_width=True)
st.write("**Total net expected saving: $738,634 / year.**")
st.write(
    "Assumptions are stated, not hidden: action 1 assumes 30% accept and 70% of those "
    "would otherwise have churned (net of the 20% discount cost); action 2 assumes 25% "
    "accept, 60% stay, bundle cost $5/customer/month; action 3 assumes 50% reached, "
    "35% stay, $8 per call. Pilot each action on a small group and measure the real "
    "rates before scaling."
)

st.subheader("What to do Monday morning")
st.write(
    "1. **Call the high-risk list first** — the model ranks customers; the save desk "
    "works down the probability list, not alphabetically.\n"
    "2. **Stop selling month-to-month as the default** — every new fibre customer on "
    "month-to-month starts at ~42% churn risk.\n"
    "3. **Bundle tech support into fibre plans** — no-support fibre customers are the "
    "most expensive churners to replace.\n"
    "4. **Track it:** re-score monthly; report the share of revenue at risk and the "
    "save rate of each action."
)

st.subheader("Limitations (honest)")
st.write(
    "- The model predicts *who* churns, not *why* in a causal sense — fibre customers "
    "churn more, but switching them to DSL is not a retention strategy.\n"
    "- Expected savings rest on assumed accept/stay rates — pilot and measure.\n"
    "- No tenure or discount history in the data, so long-term contract value is "
    "estimated from current monthly charges only."
)
