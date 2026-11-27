"""Deterministic feature preparation (learns nothing from the data, so it cannot leak)."""
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import ADDONS, CAT, SEED


def prepare(df: pd.DataFrame):
    """Return (X, y). Collapses redundant levels, encodes Yes/No, one-hot encodes CAT columns."""
    d = df.copy()
    y = d.pop("Churn")
    for c in ADDONS + ["MultipleLines"]:
        d[c] = d[c].replace({"No internet service": "No", "No phone service": "No"})
    d["NumAddons"] = (d[ADDONS] == "Yes").sum(axis=1)
    for c in [c for c in d.columns if set(d[c].unique()) <= {"Yes", "No"}]:
        d[c] = (d[c] == "Yes").astype(int)
    d["IsMale"] = (d.pop("gender") == "Male").astype(int)
    d = pd.get_dummies(d, columns=CAT, dtype=int)
    return d, y


def group_of(col: str) -> str:
    """Map a one-hot column (e.g. 'Contract_Two year') back to its original variable."""
    for k in CAT:
        if col.startswith(k + "_"):
            return k
    return col


def split(X, y, test_size=0.2, seed=SEED):
    """Stratified train/test split (the test set is used once, for final evaluation)."""
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)
