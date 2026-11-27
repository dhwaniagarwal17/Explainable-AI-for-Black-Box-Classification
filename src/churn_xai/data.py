"""Loading and cleaning the raw Telco churn table."""
import pandas as pd

from .config import DATA_DIR, DATA_URL, LOCAL_NAMES


def load_raw(path=None) -> pd.DataFrame:
    """Load the raw CSV from `path`, the data/ folder, or the public mirror."""
    if path is not None:
        return pd.read_csv(path)
    for name in LOCAL_NAMES:
        p = DATA_DIR / name
        if p.exists():
            return pd.read_csv(p)
    try:
        return pd.read_csv(DATA_URL)
    except Exception as exc:  # network failure
        raise RuntimeError(
            "Could not load the dataset. Download it from Kaggle (blastchar/telco-customer-churn) "
            f"and place the CSV in {DATA_DIR}.") from exc


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Fix known issues.

    * `TotalCharges` is text with blanks; the blanks are customers with tenure 0
      (nothing billed yet), so they are filled with 0, not the mean.
    * `customerID` is an identifier and is dropped.
    * `Churn` becomes 0/1.
    """
    df = raw.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].astype(str).str.strip(), errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)
    df = df.drop(columns=[c for c in ["customerID"] if c in df.columns])
    df["Churn"] = (df["Churn"] == "Yes").astype(int)
    return df
