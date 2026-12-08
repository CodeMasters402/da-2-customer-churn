"""Screenshot all 6 Streamlit pages with Playwright (waits for real render)."""
import sys
from pathlib import Path
from playwright.sync_api import sync_playwright

BASE = "http://127.0.0.1:8502"
OUT = Path("images")
PAGES = [
    ("app_overview", ""),
    ("app_EDA", "EDA"),
    ("app_Model_Performance", "Model_Performance"),
    ("app_SHAP", "SHAP"),
    ("app_Churn_Predictor", "Churn_Predictor"),
    ("app_Business_Recommendations", "Business_Recommendations"),
]

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page(viewport={"width": 1400, "height": 950})
    for name, slug in PAGES:
        url = f"{BASE}/{slug}" if slug else BASE
        page.goto(url, wait_until="networkidle")
        # Wait until Streamlit has rendered actual content (not the skeleton).
        try:
            page.wait_for_selector("text=Telco", timeout=30000)
        except Exception:
            pass
        page.wait_for_timeout(4000)
        page.screenshot(path=str(OUT / f"{name}.png"))
        print(name, "->", (OUT / f"{name}.png").stat().st_size, "bytes")
    browser.close()
print("done")
