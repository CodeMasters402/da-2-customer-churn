# DA-2 — Customer Churn Analysis & Prediction: Build Log

## 2026-12-05 — Scaffold
- Brief read: 42-page portfolio PDF, DA-2 section (pages 6–7). IBM Telco Customer Churn (Kaggle, ~7,043 rows, 21 cols).
- Architecture (task spec): 5 notebooks (01 EDA, 02 preprocessing/feature engineering, 03 baseline models, 04 tuned model + SHAP, 05 business insights), src/preprocess.py + src/train.py + src/predict.py, 6-page Streamlit app, pytest, README, LINKEDIN_POST.md.
- Created folder structure: data/raw, data/processed, notebooks, src, models, app/pages, tests, images, reports.
- Created project venv (venv/, gitignored). Installing: pandas, numpy, matplotlib, seaborn, scipy, scikit-learn, imbalanced-learn, shap, xgboost, lightgbm, joblib, streamlit, jupyter, nbformat, pytest, kaggle, plotly.
- Git repo initialised locally (CodeMasters402 / codemasters402@gmail.com). NO GitHub repo, NO pushes — Farhan's order 2026-12-05: build locally only.

## 2026-12-05 — Environment + data
- venv installs complete (TMPDIR moved to ~/workspace/.pip-tmp: /tmp tmpfs 512MB was too small for pip builds): pandas 3.1.2, numpy 2.5.5, scipy 1.18.1, scikit-learn 1.9.1, imbalanced-learn 0.14.2, shap 0.54.1, xgboost 3.4.1, lightgbm 4.7.0, streamlit 1.68.0, plotly 7.2.0, pytest 9.2.0, kaggle 2.2.5, jupyter 1.1.1. Pinned in requirements.txt (pip freeze).
- Dataset downloaded via Kaggle CLI (blastchar/telco-customer-churn): 7,043 rows, 21 cols.
- Cleaning verified: 11 blank TotalCharges rows dropped, 22 duplicates dropped -> 7,010 rows, churn rate 26.5%, 0 nulls. Saved data/processed/telco_clean.csv.

## 2026-12-05 — Notebook 01 EDA (executed, 0 errors)
- 26 cells: cleaning, overall churn, churn by contract/tenure/internet/payment/senior/tech-support, monthly-charges distribution, correlation heatmap. Every chart has a "What this shows" takeaway. 9 figures in reports/figures/, chart rendering verified by eye.
- Key numbers: month-to-month 42.6% vs two-year 2.8%; tenure 0-12 months 47.6%; fibre 41.8% vs DSL 18.9%; electronic check 45.1%; no tech support 31.1% vs 15.2% with it; churners pay $74.60 vs $61.39/month.
- Fixed one takeaway after checking numbers (tech support 42% -> 31%).

## 2026-12-05 — Notebook 02 preprocessing/feature engineering (executed, 0 errors)
- 19 cells: chi-square tests (all categoricals significant except gender), Welch t-tests (monthly charges $74.60 vs $61.39, tenure 18 vs 38 months, both p<0.001), feature engineering (num_services, avg_monthly, is_month_to_month, is_fibre), K-Means elbow (k=4) + named segments.
- Corrected two findings against the real numbers before finalising: add-on churn curve is non-monotonic overall (0 services 21% mixes in no-internet customers at 7%); internet-only curve falls 52% -> 5%. Segment naming fixed (two clusters were both "Long-term loyalists"; now split into Long-term high spenders vs Long-term loyalists).
- Segments: New high spenders 48% churn (n=2,270), New budget customers 25%, Long-term high spenders 15%, Long-term loyalists 5%. Saved data/processed/telco_features.csv.
- Design decision recorded: engineered features stay analysis-only; the production pipeline uses the 19 raw features (trees can learn the combinations; keeps predict.py simple). Engineered features listed as improvement candidates in README.

## 2026-12-05 — Notebook 03 baseline models (executed, 0 errors)
- 11 cells: stratified 80/20 split; LR, RF, XGBoost, LightGBM in pipelines with class_weight=balanced; comparison table + ROC curves + confusion matrices; SMOTE sensitivity check.
- Results (test, n=1,402): logistic regression ROC-AUC 0.8464 (best, recall 0.779), random forest 0.8357, XGBoost 0.8390 (recall only 0.518), LightGBM 0.8358. SMOTE 0.8369 < class_weight 0.8390, not kept.
- Corrected the write-up against the real numbers: logistic regression leads (not the trees) — the draft claim was wrong.

## 2026-12-05 — Notebook 04 tuned model + SHAP (executed, 0 errors)
- 19 cells: re-fit baselines, GridSearchCV (5-fold, ROC-AUC) on the winner, threshold check, SHAP global + beeswarm + one-customer explanation, model + metrics saved.
- Winner: logistic regression (baseline ROC-AUC 0.8464). GridSearch best C=1.0 (the default) — tuning gained +0.0000; the grid confirmed the default was already optimal. Final test ROC-AUC 0.8464, F1 0.6175, recall 0.779, precision 0.512. TARGET >= 0.80 MET.
- Thresholds: 0.3 -> recall 0.943 / precision 0.435; 0.5 -> 0.779 / 0.512; 0.6 -> 0.682 / 0.562.
- SHAP top drivers: tenure (1.18), TotalCharges (0.55), fibre (0.34), month-to-month (0.31). Fixed the write-up: monthly charges is NOT a top SHAP driver (total charges is).
- Saved models/churn_model.pkl (5.4 KB) + reports/metrics.json.
- Note: one nbconvert run failed first with a NameError (f1_score not imported in the threshold cell); fixed the import and re-ran clean.

## 2026-12-05 — Notebook 05 business insights (executed, 0 errors)
- 12 cells: scored all 7,010 customers with the tuned model; revenue at risk (P>0.6) $182,976/month = 40.2% of $454,870 monthly revenue; $2.20M annualised; 2,337 high-risk customers (33.3%).
- Three quantified retention actions, total net expected saving $738,634/year (assumptions stated in the notebook: accept/stay rates per action).
- Risk concentrated in month-to-month contracts and fibre customers.

## 2026-12-05 — Tests (9 passed)
- tests/test_predict.py: cleaning shape/nulls, model loads, single prediction in [0,1] with risk label, missing-column errors (single + batch), batch shape, risk bands, required columns complete. 9 passed in 3.87s.

## 2026-12-05 — Streamlit app (6 pages, all verified)
- Native multipage app: app/Overview.py + app/pages/02_EDA.py, 03_Model_Performance.py, 04_SHAP.py, 05_Churn_Predictor.py, 06_Business_Recommendations.py.
- Entry file renamed streamlit_app.py -> Overview.py so the sidebar shows "Overview" instead of "streamlit app".
- Verified live on http://127.0.0.1:8502: all 6 pages screenshot-checked by eye (Playwright, real render wait) — Overview KPIs, EDA charts + contract filter, model comparison table + ROC curves, SHAP global charts + per-customer explanation, predictor form + batch upload section, business recommendations + revenue chart.
- Interaction test passed: predictor form submit renders "Churn probability 71.9%" (default customer) + risk + top 3 SHAP reasons; SHAP slider section renders probability + actual outcome + drivers.
- Screenshots in images/app_*.png (used in README). Screenshot tooling: screenshot_app.py, test_app_interaction.py (Playwright + ms-playwright chromium_headless_shell; /opt/meta-chromium/chrome is locked to the Hatch harness and cannot be used directly; /tmp tmpfs too small for pip builds — TMPDIR=~/workspace/.pip-tmp).
- Fixed one invented-numbers bug before shipping: the Business Recommendations page first hardcoded per-action figures; replaced with the real NB05 numbers (action 1: 2,302 customers / $179,590 / $323,263; action 2: 1,611 / $138,087 / $224,391; action 3: 1,324 / $93,465 / $190,980; total $738,634/yr).

## 2026-12-05 — README + LinkedIn draft
- README: summary, business problem, key results + model comparison table, architecture, tech stack, setup (local-only, no GitHub URL — repo not created per Farhan's order), screenshots, "what I would improve next".
- LINKEDIN_POST.md: ~150-word draft only. No LinkedIn Project entry created (halted).
- Server left running: http://127.0.0.1:8502 (dies on host reboot; restart with `./venv/bin/streamlit run app/Overview.py` from the project root).
- NO GitHub repo created, NOTHING pushed — per Farhan's order 2026-12-05.
