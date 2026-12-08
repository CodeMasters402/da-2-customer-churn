I built a churn prediction system for a telecom company — and it found $2.2M a year in revenue at risk.

Starting from 7,010 IBM Telco customers, I cleaned the data, tested which factors actually drive churn (chi-square + t-tests), and segmented customers with K-Means. Month-to-month contracts churn at 42.6% vs 2.8% for two-year contracts, and the first year is the danger zone.

I then trained four models — logistic regression, random forest, XGBoost, LightGBM — and tuned the winner. The final model hits ROC-AUC 0.846 and catches 78% of churners on held-out data. SHAP explains every prediction, so the retention team sees why each customer is at risk.

The business case: 2,337 high-risk customers hold $183K/month in revenue. Three quantified retention actions are worth an expected $739K/year in net saving.

Full project: 5 Jupyter notebooks, a 6-page Streamlit app with a live churn predictor, and a 9-test pytest suite — all in Python, scikit-learn, SHAP and Streamlit.
