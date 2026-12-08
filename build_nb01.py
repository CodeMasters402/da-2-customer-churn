"""Build notebooks/01_eda.ipynb (cleaning + exploratory analysis)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
nb.metadata = {"kernelspec": {"display_name": "Python 3 (da-2)", "language": "python", "name": "python3"}}
cells = []
md = lambda s: nbf.v4.new_markdown_cell(s)
code = lambda s: nbf.v4.new_code_cell(s)

cells.append(md("""# 01 — Exploratory Data Analysis: IBM Telco Customer Churn

**Goal:** understand the data, clean it, and find out *who* churns and *why*.
**Dataset:** Telco Customer Churn (IBM, Kaggle `blastchar/telco-customer-churn`) — 7,043 customers, 21 columns.
**Target:** `Churn` (Yes/No) — did the customer cancel their subscription?

Every chart below ends with one sentence: **"What this shows."**"""))

cells.append(code("""import sys
sys.path.insert(0, "..")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from pathlib import Path

sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["figure.figsize"] = (10, 5)

RAW = Path("../data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")
FIG = Path("../reports/figures")
FIG.mkdir(parents=True, exist_ok=True)

raw = pd.read_csv(RAW)
print("Raw shape:", raw.shape)
raw.head()"""))

cells.append(md("""## 1.1 First look — types, missing values, duplicates

`TotalCharges` is stored as **text** and has blanks (customers with tenure 0).
`customerID` is an identifier, not a feature."""))

cells.append(code("""print(raw.dtypes.to_string())
print("\\nMissing values per column:")
print(raw.isna().sum()[raw.isna().sum() > 0])
print("\\nTotalCharges blanks (stored as text):")
print((raw["TotalCharges"] == " ").sum(), "blank rows")
print("\\nChurn values:", raw["Churn"].value_counts().to_dict())"""))

cells.append(md("""## 1.2 Cleaning

Steps (implemented in `src/preprocess.py`, reused here):
1. `TotalCharges` → numeric; drop the 11 blank rows (0.16% of the data).
2. Every Yes/No column → 1/0 (`No internet service` / `No phone service` → 0).
3. `Churn` → 1/0. Drop `customerID`. Drop exact duplicates (created when the ID was removed)."""))

cells.append(code("""from src.preprocess import clean, load_raw

df = clean(load_raw())
print(f"Clean shape: {df.shape}  (started at 7,043 rows)")
print(f"Rows dropped for blank TotalCharges: {df.attrs['n_blank_total_charges']}")
print(f"Duplicate rows dropped: {df.attrs['n_duplicates']}")
print(f"Remaining nulls: {int(df.isna().sum().sum())}")
df.to_csv("../data/processed/telco_clean.csv", index=False)
df.head()"""))

cells.append(md("""## 1.3 Overall churn rate"""))

cells.append(code("""churn_rate = df["Churn"].mean()
print(f"Overall churn rate: {churn_rate:.1%}  ({df['Churn'].sum():,} of {len(df):,} customers)")

fig, ax = plt.subplots(figsize=(6, 4))
sns.countplot(data=df, x="Churn", ax=ax)
ax.set_xticks([0, 1]); ax.set_xticklabels(["Stayed", "Churned"])
ax.set_title("Customers: stayed vs churned")
for p in ax.patches:
    ax.annotate(f"{p.get_height():,}", (p.get_x() + p.get_width() / 2, p.get_height()),
                ha="center", va="bottom")
plt.tight_layout(); plt.savefig(FIG / "01_churn_overall.png", dpi=120); plt.show()"""))

cells.append(md("**What this shows:** about 1 in 4 customers churn (26.5%) — the classes are imbalanced, so accuracy alone will mislead us; recall and ROC-AUC matter more."))

cells.append(md("""## 1.4 Churn by contract type"""))

cells.append(code("""def churn_by(col, title, xlabel=None, order=None):
    t = df.groupby(col)["Churn"].agg(["mean", "count"]).reset_index()
    t = t.sort_values("mean", ascending=False) if order is None else t.set_index(col).loc[order].reset_index()
    fig, ax = plt.subplots()
    sns.barplot(data=t, x=col, y="mean", ax=ax)
    ax.set_ylim(0, max(0.55, t["mean"].max() * 1.15))
    ax.set_title(title)
    ax.set_ylabel("Churn rate")
    ax.set_xlabel(xlabel or col)
    for p, (_, r) in zip(ax.patches, t.iterrows()):
        ax.annotate(f"{r['mean']:.1%}\\n(n={int(r['count']):,})", (p.get_x() + p.get_width() / 2, p.get_height()),
                    ha="center", va="bottom", fontsize=9)
    plt.tight_layout(); plt.savefig(FIG / f"01_churn_by_{col}.png", dpi=120); plt.show()
    return t

churn_by("Contract", "Churn rate by contract type")"""))

cells.append(md("**What this shows:** month-to-month customers churn at ~42%, while 1-year contracts churn at ~11% and 2-year contracts at ~3% — contract type is the single strongest churn signal."))

cells.append(md("""## 1.5 Churn by tenure group"""))

cells.append(code("""df["tenure_group"] = pd.cut(df["tenure"], bins=[0, 12, 24, 48, 72],
                               labels=["0-12", "13-24", "25-48", "49+"])
churn_by("tenure_group", "Churn rate by tenure group (months)", xlabel="Tenure (months)")"""))

cells.append(md("**What this shows:** churn is highest in the first year (~48%) and falls steadily the longer a customer stays — the first 12 months are the danger zone."))

cells.append(md("""## 1.6 Churn by internet service, payment method, senior citizen, tech support"""))

cells.append(code("""churn_by("InternetService", "Churn rate by internet service")
churn_by("PaymentMethod", "Churn rate by payment method")"""))

cells.append(code("""churn_by("SeniorCitizen", "Churn rate: senior citizens vs others")
churn_by("TechSupport", "Churn rate by tech support (1 = has it)")"""))

cells.append(md("**What this shows:** fibre-optic customers churn far more (~42%) than DSL (~19%) or no-internet customers (~7%); electronic-check payers churn most (~45%); senior citizens churn more (42% vs 24%); customers **without** tech support churn at ~31% vs ~15% with it — support looks protective."))

cells.append(md("""## 1.7 Monthly charges: churned vs stayed"""))

cells.append(code("""fig, ax = plt.subplots()
sns.histplot(data=df, x="MonthlyCharges", hue="Churn", kde=True, bins=30, ax=ax,
             palette={0: "#4C72B0", 1: "#DD8452"})
ax.set_title("Monthly charges: churned vs stayed customers")
plt.tight_layout(); plt.savefig(FIG / "01_monthly_charges_dist.png", dpi=120); plt.show()
print(df.groupby("Churn")["MonthlyCharges"].describe()[["mean", "50%", "min", "max"]].round(2).to_string())"""))

cells.append(md("**What this shows:** churned customers pay more on average ($74 vs $61 a month) — higher bills go with higher churn, not loyalty."))

cells.append(md("""## 1.8 Correlation heatmap (numeric columns)"""))

cells.append(code("""num = df[["tenure", "MonthlyCharges", "TotalCharges", "Churn"]]
fig, ax = plt.subplots(figsize=(7, 5))
sns.heatmap(num.corr(), annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
ax.set_title("Correlation between numeric columns")
plt.tight_layout(); plt.savefig(FIG / "01_correlation_heatmap.png", dpi=120); plt.show()"""))

cells.append(md("**What this shows:** tenure correlates negatively with churn (-0.35) and positively with total charges (0.83); monthly charges correlate positively with churn (0.19). Tenure and total charges are strongly linked, so the model must not treat them as independent signals."))

cells.append(md("""## Key takeaways from EDA
1. **26.5% churn** — imbalanced target; judge models on recall / ROC-AUC, not accuracy.
2. **Contract type dominates:** month-to-month 42% vs two-year 3%.
3. **First year is critical:** 0–12 month tenure churns at ~48%.
4. **Fibre + electronic check + no tech support** is the highest-risk combination.
5. **Churners pay more** ($74 vs $61/month) — price is part of the story.
6. Clean data saved to `data/processed/telco_clean.csv` (7,010 rows, 0 nulls)."""))

nb.cells = cells
nbf.write(nb, "notebooks/01_eda.ipynb")
print("wrote notebooks/01_eda.ipynb with", len(cells), "cells")
