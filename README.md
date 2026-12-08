# Customer Churn Analysis & Prediction — Telco

Why do telecom customers cancel, who will cancel next, and what should the company do about it? This project answers all three: an exploratory analysis of 7,010 IBM Telco customers, a machine-learning model that predicts churn (ROC-AUC **0.846**), SHAP explanations of every prediction, and a quantified retention plan worth an expected **$738,634/year**.

![Streamlit app — Overview](images/app_overview.png)

## Business problem

A telecom company loses 26.5% of its customers. Each lost customer is lost monthly revenue — and acquiring a replacement costs far more than keeping one. The company needs to know **who** is about to churn, **why**, and **what offer** would keep them.

## Key results

| Metric | Value |
|---|---|
| Customers analysed | 7,010 |
| Overall churn rate | 26.5% |
| Best model | Tuned Logistic Regression |
| Test ROC-AUC | **0.846** |
| Test recall (churners caught) | 0.779 |
| Test precision | 0.512 |
| Revenue at risk (P(churn) > 0.6) | **$182,976 / month** (40.2% of revenue) |
| Expected net saving from 3 retention actions | **$738,634 / year** |

### What drives churn
- **Contract type dominates:** month-to-month customers churn at 42.6%, two-year contracts at 2.8%.
- **The first year is critical:** tenure 0–12 months churns at 47.6%.
- **Fibre + electronic check + no tech support** is the highest-risk combination.
- **Churners pay more:** $74.60/month on average vs $61.39 for customers who stay.
- **Services bind customers:** among internet customers, churn falls from 52% with no add-ons to 5% with all six.
- **Segments (K-Means):** New high spenders churn at 48%; Long-term loyalists at 5%.

### Model comparison (held-out test set, n = 1,402)

| Model | ROC-AUC | Recall | Precision | F1 |
|---|---|---|---|---|
| Logistic Regression (tuned, C=1.0) | **0.846** | 0.779 | 0.512 | 0.618 |
| XGBoost | 0.839 | 0.518 | 0.630 | 0.568 |
| LightGBM | 0.836 | 0.709 | 0.539 | 0.612 |
| Random Forest | 0.836 | 0.709 | 0.556 | 0.623 |

SMOTE was tested and did not beat `class_weight="balanced"` (0.837 vs 0.839), so it was not kept. GridSearchCV confirmed the default C=1.0 was already optimal for logistic regression.

## Architecture

```
data/raw/          Telco CSV (Kaggle, 7,043 rows) — downloaded, not committed
data/processed/    telco_clean.csv (7,010 rows) + telco_features.csv
notebooks/         01_eda → 02_preprocessing_feature_engineering → 03_baseline_models
                   → 04_tuned_model_shap → 05_business_insights
src/               preprocess.py (cleaning) · train.py (baselines + tuning)
                   · predict.py (single + batch prediction, SHAP drivers)
models/            churn_model.pkl (saved sklearn Pipeline)
app/               Streamlit app (6 pages): Overview, EDA, Model Performance,
                   SHAP explainability, Churn Predictor, Business Recommendations
tests/             pytest suite (9 tests)
reports/           metrics.json + figures
```

The modelling pipeline is a single sklearn `Pipeline`: `StandardScaler` for numeric columns, one-hot encoding for categoricals, binary 0/1 columns passed through, then the classifier. The same pipeline object is saved and loaded by the app, so training and serving can never drift apart.

## Streamlit app

Six pages (run locally — see Setup):

1. **Overview** — project summary + 4 KPI cards (customers, churn rate, revenue at risk, ROC-AUC).
2. **EDA** — the 6 most important charts, with a contract-type filter.
3. **Model performance** — comparison table, ROC curves, confusion matrices.
4. **SHAP explainability** — global drivers (bar + beeswarm) and one-customer explanations.
5. **Churn predictor** — enter a customer's details, get churn probability + risk label + top 3 SHAP reasons; plus batch CSV upload with downloadable results.
6. **Business recommendations** — revenue at risk and the 3 retention actions with expected savings.

![EDA page](images/app_EDA.png)
![Churn predictor page](images/app_Churn_Predictor.png)

## Tech stack

Python 3.12 · pandas · NumPy · scikit-learn · XGBoost · LightGBM · imbalanced-learn · SHAP · matplotlib · seaborn · Streamlit · Plotly · pytest · Jupyter

## Setup

```bash
# 1. Enter the project folder
cd da-2-customer-churn

# 2. Create the environment
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# 3. Download the data (Kaggle API token in ~/.kaggle/kaggle.json)
kaggle datasets download -d blastchar/telco-customer-churn -p data/raw --unzip

# 4. Clean + train (reproduces models/churn_model.pkl and reports/metrics.json)
python -m src.preprocess
python -m src.train

# 5. Run the tests
python -m pytest tests/ -q

# 6. Launch the app
streamlit run app/Overview.py
```

To reproduce the notebooks: `jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb` (they run top to bottom without errors).

## What I would improve next

- **Use the engineered features in the model** (`num_services`, `avg_monthly`, K-Means segment) — they carry signal the raw columns only imply.
- **Calibrate probabilities** (the model is slightly over-confident at the top end) and pick the operating threshold from the cost of a false alarm vs a missed churner.
- **Add tenure/discount history** if the business can supply it — contract value over time is currently estimated from monthly charges only.
- **Pilot the retention actions** and replace the assumed accept/stay rates with measured ones; re-score monthly and track revenue at risk as the KPI.
- **Try a survival model** (time-to-churn) so the team knows *when* a customer will leave, not just *whether*.
