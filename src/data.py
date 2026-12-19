"""Data loading and cleaning for Customer-Churn-AI."""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = PROJECT_ROOT / "data" / "Telco-Customer-Churn.csv"
CLEAN_PATH = PROJECT_ROOT / "data" / "churn_clean.csv"

TARGET = "Churn"
NUM_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]


def clean_raw(df: pd.DataFrame) -> pd.DataFrame:
    """Same cleaning as 01_eda.ipynb: numeric TotalCharges, drop blanks, drop customerID."""
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.dropna(subset=["TotalCharges"])
    df = df.drop(columns=["customerID"])
    return df.reset_index(drop=True)


def build_clean_csv() -> pd.DataFrame:
    """Read the raw Kaggle file, clean it, and write data/churn_clean.csv."""
    df = clean_raw(pd.read_csv(RAW_PATH))
    df.to_csv(CLEAN_PATH, index=False)
    return df


def load_clean() -> pd.DataFrame:
    """Load the cleaned dataset (builds it from the raw file if missing)."""
    if not CLEAN_PATH.exists():
        return build_clean_csv()
    return pd.read_csv(CLEAN_PATH)


def get_xy(df: pd.DataFrame):
    X = df.drop(columns=[TARGET])
    y = (df[TARGET] == "Yes").astype(int)
    return X, y


def split(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42):
    """Stratified 80/20 split, identical to the notebooks."""
    X, y = get_xy(df)
    return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)
