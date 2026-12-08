"""Interaction test: submit the predictor form and check the SHAP slider section."""
from playwright.sync_api import sync_playwright

BASE = "http://127.0.0.1:8502"

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page(viewport={"width": 1400, "height": 950})

    # Predictor: click Predict with default values (Female, DSL, month-to-month, 12mo, $70)
    page.goto(f"{BASE}/Churn_Predictor", wait_until="networkidle")
    page.wait_for_selector("text=Predict one customer", timeout=30000)
    page.wait_for_timeout(3000)
    page.get_by_role("button", name="Predict").click()
    page.wait_for_selector("text=Churn probability", timeout=30000)
    page.wait_for_timeout(2000)
    body = page.inner_text("body")
    for needle in ["Churn probability:", "Risk:", "Top 3 reasons"]:
        print(("OK  " if needle in body else "MISS"), needle)
    page.screenshot(path="images/app_predictor_result.png")
    print("predictor result screenshot saved")

    # SHAP page: move the customer slider and check the explanation renders
    page.goto(f"{BASE}/SHAP", wait_until="networkidle")
    page.wait_for_selector("text=Explain one customer", timeout=30000)
    page.wait_for_timeout(4000)
    body = page.inner_text("body")
    for needle in ["Churn probability", "Actually", "SHAP value"]:
        print(("OK  " if needle in body else "MISS"), needle)
    page.screenshot(path="images/app_shap_explain.png", full_page=False)
    print("shap explain screenshot saved")
    browser.close()
print("done")
