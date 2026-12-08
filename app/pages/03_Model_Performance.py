"""DA-2 — Streamlit page: Model performance."""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.metrics import auc, roc_curve
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.preprocess import PROCESSED_PATH, TARGET
from src.train import get_models

st.set_page_config(page_title="Model performance", page_icon="🎯", layout="wide")
st.title("🎯 Model Performance")

ROOT = Path(__file__).resolve().parent.parent.parent
metrics = json.loads((ROOT / "reports" / "metrics.json").read_text())

st.subheader("Comparison on the held-out test set (n = 1,402)")
comp = pd.DataFrame(metrics["models"]).T[
    ["accuracy", "precision", "recall", "f1", "roc_auc"]
].sort_values("roc_auc", ascending=False)
comp.columns = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
st.dataframe(comp.style.format("{:.3f}").highlight_max(axis=0, color="#c8e6c9"))
st.write(
    "**What this shows:** logistic regression leads on ROC-AUC (0.846) and recall "
    "(0.779). All four models clear the 0.80 ROC-AUC bar. SMOTE did not beat "
    "`class_weight` (0.837 vs 0.839) and was not kept."
)

st.subheader("ROC curves")
st.image(str(ROOT / "reports" / "figures" / "03_roc_curves.png"),
         caption="ROC curves — all four baselines on the test set.")

st.subheader("Confusion matrices (best two models)")
st.image(str(ROOT / "reports" / "figures" / "03_confusion_matrices.png"),
         caption="Logistic regression (left) catches 289 of 371 churners; XGBoost (right) is more conservative.")

st.subheader("What the final model gets right — and wrong")
best = metrics["models"]["tuned_" + metrics["best_baseline"]]
cm = best["confusion_matrix"]
st.write(
    f"- **True positives (churners caught):** {cm[1][1]} of {cm[1][0] + cm[1][1]} churners "
    f"(recall {best['recall']:.1%}).\n"
    f"- **False alarms:** {cm[0][1]} stayers flagged as churners — the price of catching more churners.\n"
    f"- **Missed churners:** {cm[1][0]} — these are the customers the retention team never hears about.\n"
    "- Lowering the decision threshold to 0.3 catches 94% of churners but flags 805 customers; "
    "the app therefore shows the probability and lets the team work down the ranked list."
)
