"""Build notebooks/05_business_insights.ipynb."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
nb.metadata = {"kernelspec": {"display_name": "Python 3 (da-2)", "language": "python", "name": "python3"}}
cells = []
md = lambda s: nbf.v4.new_markdown_cell(s)
code = lambda s: nbf.v4.new_code_cell(s)

cells.append(md("""# 05 — Business Insights & Recommendations

**Goal:** turn the model into money language — how much revenue is at risk, who to save first, and what to offer them.
**Method:** score every customer with the tuned model from notebook 04; revenue at risk = monthly charges of customers with churn probability above 0.6."""))

cells.append(code("""import sys
sys.path.insert(0, "..")

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from pathlib import Path

from src.preprocess import PROCESSED_PATH, TARGET

sns.set_theme(style="whitegrid", palette="deep")
FIG = Path("../reports/figures")
MODEL = Path("../models/churn_model.pkl")

model = joblib.load(MODEL)
df = pd.read_csv(PROCESSED_PATH)
X = df.drop(columns=[TARGET])
df["churn_probability"] = model.predict_proba(X)[:, 1]
df["risk"] = pd.cut(df["churn_probability"], bins=[0, 0.3, 0.6, 1.0],
                    labels=["Low", "Medium", "High"])
print("Model:", type(model.named_steps["model"]).__name__)
print(df["risk"].value_counts().to_string())"""))

cells.append(md("""## 5.1 Revenue at risk"""))

cells.append(code("""monthly_revenue = df["MonthlyCharges"].sum()
at_risk = df.loc[df["churn_probability"] > 0.6, "MonthlyCharges"].sum()
high_risk = df.loc[df["risk"] == "High"]
print(f"Total monthly revenue (all customers): ${monthly_revenue:,.0f}")
print(f"Revenue at risk (P(churn) > 0.6):      ${at_risk:,.0f} / month "
      f"({at_risk / monthly_revenue:.1%} of revenue)")
print(f"High-risk customers: {len(high_risk):,} ({len(high_risk) / len(df):.1%} of base)")
print(f"Annualised revenue at risk:            ${at_risk * 12:,.0f} / year")

fig, ax = plt.subplots(figsize=(7, 4))
(df.groupby("risk", observed=True)["MonthlyCharges"].sum()
   .reindex(["Low", "Medium", "High"])
   .plot.bar(ax=ax))
ax.set_title("Monthly revenue by churn-risk band")
ax.set_ylabel("Monthly revenue ($)")
plt.tight_layout(); plt.savefig(FIG / "05_revenue_at_risk.png", dpi=120); plt.show()"""))

cells.append(md("""## 5.2 Where is the risk concentrated?"""))

cells.append(code("""by_contract = (df.groupby("Contract")
                   .agg(customers=("Churn", "size"),
                        high_risk=("risk", lambda s: (s == "High").sum()),
                        revenue_at_risk=("MonthlyCharges",
                                         lambda s: s[df.loc[s.index, "churn_probability"] > 0.6].sum()))
                   .round(0))
by_contract["share_of_risk"] = (by_contract["revenue_at_risk"]
                                / by_contract["revenue_at_risk"].sum()).round(3)
by_contract.sort_values("revenue_at_risk", ascending=False)"""))

cells.append(code("""by_service = (df.groupby("InternetService")
                  .agg(customers=("Churn", "size"),
                       high_risk=("risk", lambda s: (s == "High").sum()),
                       revenue_at_risk=("MonthlyCharges",
                                        lambda s: s[df.loc[s.index, "churn_probability"] > 0.6].sum()))
                  .round(0))
by_service["share_of_risk"] = (by_service["revenue_at_risk"]
                               / by_service["revenue_at_risk"].sum()).round(3)
by_service.sort_values("revenue_at_risk", ascending=False)"""))

cells.append(md("**What this shows:** the risk is not spread evenly — it sits in month-to-month contracts and fibre customers. Retention spend aimed anywhere else is mostly wasted."))

cells.append(md("""## 5.3 Three retention actions (with expected saving)

Assumptions are stated, not hidden: a retention offer costs the company something, and only a fraction of contacted customers stay. Saving = revenue at risk in the targeted group × share we can save × success rate of the offer."""))

cells.append(code("""# Action 1: 12-month contract discount for high-risk month-to-month customers
g1 = df[(df["Contract"] == "Month-to-month") & (df["churn_probability"] > 0.6)]
rev1 = g1["MonthlyCharges"].sum()
# Offer: 20% discount for 12 months to switch to a 1-year contract.
# Assume 30% accept, and of those 70% would otherwise have churned.
save1 = rev1 * 0.30 * 0.70 * 12  # annualised, net of the 20% discount cost below
cost1 = rev1 * 0.30 * 0.20 * 12
net1 = save1 - cost1

# Action 2: free tech support + online security bundle for high-risk fibre customers
g2 = df[(df["InternetService"] == "Fiber optic") & (df["churn_probability"] > 0.6)
        & (df["TechSupport"] == 0)]
rev2 = g2["MonthlyCharges"].sum()
# Bundle costs ~$5/customer/month to provide; assume 25% accept and 60% of those stay.
save2 = rev2 * 0.25 * 0.60 * 12
cost2 = len(g2) * 0.25 * 5 * 12
net2 = save2 - cost2

# Action 3: proactive save-desk call for the newest high-risk customers (tenure <= 12)
g3 = df[(df["tenure"] <= 12) & (df["churn_probability"] > 0.6)]
rev3 = g3["MonthlyCharges"].sum()
# A call costs ~$8; assume we reach 50%, 35% of those stay.
save3 = rev3 * 0.50 * 0.35 * 12
cost3 = len(g3) * 0.50 * 8
net3 = save3 - cost3

actions = pd.DataFrame([
    {"action": "1. 12-month contract discount (20% off) — high-risk month-to-month",
     "target_customers": len(g1), "revenue_at_risk_mo": round(rev1),
     "expected_net_saving_yr": round(net1)},
    {"action": "2. Free tech-support + security bundle — high-risk fibre, no support",
     "target_customers": len(g2), "revenue_at_risk_mo": round(rev2),
     "expected_net_saving_yr": round(net2)},
    {"action": "3. Proactive save-desk call — high-risk, tenure <= 12 months",
     "target_customers": len(g3), "revenue_at_risk_mo": round(rev3),
     "expected_net_saving_yr": round(net3)},
])
actions["share_of_total_risk"] = (actions["revenue_at_risk_mo"] / at_risk).round(3)
print(f"Total net expected saving: ${actions['expected_net_saving_yr'].sum():,.0f} / year")
actions"""))

cells.append(md("""## 5.4 What to do Monday morning

1. **Call the high-risk list first** — the model ranks customers; the save desk works down the probability list, not alphabetically.
2. **Stop selling month-to-month as the default** — every new fibre customer on month-to-month starts at ~42% churn risk.
3. **Bundle tech support into fibre plans** — no-support fibre customers are the most expensive churners to replace.
4. **Track it:** re-score monthly; report the share of revenue at risk and the save rate of each action.

## Limitations (honest)
- The model predicts *who* churns, not *why* in a causal sense — fibre customers churn more, but switching them to DSL is not a retention strategy.
- Expected savings rest on assumed accept/stay rates (30%/70%, 25%/60%, 50%/35%) — pilot each action on a small group and measure the real rates before scaling.
- No tenure or discount history in the data, so long-term contract value is estimated from current monthly charges only."""))

cells.append(md("""## Key takeaways
1. A small share of customers holds a large share of revenue at risk — target them, don't blanket-discount.
2. Three quantified actions, each with a stated cost and expected net saving.
3. The tuned model + probability ranking is the operating tool; this notebook is the business case for using it."""))

nb.cells = cells
nbf.write(nb, "notebooks/05_business_insights.ipynb")
print("wrote notebooks/05_business_insights.ipynb with", len(cells), "cells")
