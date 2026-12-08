"""DA-2 — Data loading and cleaning for the IBM Telco Customer Churn dataset.

Raw file: data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv (Kaggle: blastchar/telco-customer-churn)
Clean output: data/processed/telco_clean.csv

Cleaning steps (brief NB1):
- TotalCharges is stored as text and has blanks -> coerce to numeric, drop the
  blank rows (11 rows, 0.16% of the data) and record the count.
- Convert every Yes/No column to 1/0; convert Churn to 1/0.
- Drop customerID (identifier, not a feature).
- Check duplicates (none expected) and report.
"""

from pathlib import Path

import pandas as pd

RAW_PATH = Path(__file__).resolve().parent.parent / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
PROCESSED_PATH = Path(__file__).resolve().parent.parent / "data" / "processed" / "telco_clean.csv"

BINARY_YES_NO = [
    "Partner", "Dependents", "PhoneService", "MultipleLines",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "PaperlessBilling",
]

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]

CATEGORICAL_FEATURES = [
    "gender", "InternetService", "Contract", "PaymentMethod",
]

TARGET = "Churn"


def load_raw(path: Path = RAW_PATH) -> pd.DataFrame:
    """Load the raw Telco CSV exactly as downloaded from Kaggle."""
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all cleaning steps and return the clean dataframe."""
    df = df.copy()
    n_start = len(df)

    # TotalCharges is text with blanks -> numeric, drop blanks.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    n_blank_total = int(df["TotalCharges"].isna().sum())
    df = df.dropna(subset=["TotalCharges"]).reset_index(drop=True)

    # Yes/No -> 1/0 (MultipleLines "No phone service" stays a category value,
    # handled as its own string below; only exact Yes/No are mapped).
    for col in BINARY_YES_NO:
        df[col] = df[col].map({"Yes": 1, "No": 0})
    # MultipleLines / OnlineSecurity etc. have "No internet service" / "No phone
    # service" values that are NOT Yes/No: map them to 0 as well (no service = 0).
    for col in ["MultipleLines", "OnlineSecurity", "OnlineBackup",
                "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]:
        df[col] = df[col].fillna(0).astype(int)

    df[TARGET] = df[TARGET].map({"Yes": 1, "No": 0})

    # Identifier, not a feature.
    df = df.drop(columns=["customerID"])

    # Duplicates.
    n_dupes = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)

    df.attrs["n_start"] = n_start
    df.attrs["n_blank_total_charges"] = n_blank_total
    df.attrs["n_duplicates"] = n_dupes
    df.attrs["n_final"] = len(df)
    return df


def main() -> None:
    df_raw = load_raw()
    print(f"Raw rows: {len(df_raw)}, columns: {len(df_raw.columns)}")
    df = clean(df_raw)
    print(f"Dropped blank TotalCharges rows: {df.attrs['n_blank_total_charges']}")
    print(f"Duplicate rows dropped: {df.attrs['n_duplicates']}")
    print(f"Clean rows: {df.attrs['n_final']}")
    print(f"Churn rate: {df[TARGET].mean():.4f}")
    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_PATH, index=False)
    print(f"Saved {PROCESSED_PATH}")


if __name__ == "__main__":
    main()
