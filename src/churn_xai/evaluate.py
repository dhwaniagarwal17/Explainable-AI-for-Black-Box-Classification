"""Metrics, threshold selection and bootstrap confidence intervals."""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import cross_val_predict


def metrics(y_true, proba, thr=0.5, name="model") -> dict:
    yh = (np.asarray(proba) >= thr).astype(int)
    return {"Model": name, "Threshold": round(float(thr), 3),
            "ROC-AUC": roc_auc_score(y_true, proba),
            "PR-AUC": average_precision_score(y_true, proba),
            "F1": f1_score(y_true, yh),
            "Precision": precision_score(y_true, yh, zero_division=0),
            "Recall": recall_score(y_true, yh),
            "Accuracy": accuracy_score(y_true, yh)}


def best_threshold(y_true, proba, metric=f1_score, grid=None):
    """Return (threshold, score) maximising `metric` over a grid of cut-offs."""
    grid = np.linspace(0.10, 0.90, 161) if grid is None else grid
    scores = np.array([metric(y_true, np.asarray(proba) >= t) for t in grid])
    return float(grid[scores.argmax()]), float(scores.max())


def oof_proba(est, X, y, cv):
    """Out-of-fold predicted probabilities (used to pick thresholds on TRAIN data only)."""
    return cross_val_predict(clone(est), X, y, cv=cv, method="predict_proba")[:, 1]


def bootstrap_ci(y_true, proba, thr, n=1000, seed=42) -> pd.DataFrame:
    """Percentile bootstrap 95% CIs for ROC-AUC, PR-AUC, F1 and accuracy."""
    rng = np.random.default_rng(seed)
    y_true, proba = np.asarray(y_true), np.asarray(proba)
    out = {"ROC-AUC": [], "PR-AUC": [], "F1": [], "Accuracy": []}
    for _ in range(n):
        i = rng.integers(0, len(y_true), len(y_true))
        if y_true[i].min() == y_true[i].max():
            continue
        yh = proba[i] >= thr
        out["ROC-AUC"].append(roc_auc_score(y_true[i], proba[i]))
        out["PR-AUC"].append(average_precision_score(y_true[i], proba[i]))
        out["F1"].append(f1_score(y_true[i], yh))
        out["Accuracy"].append(accuracy_score(y_true[i], yh))
    return pd.DataFrame({k: {"mean": np.mean(v), "2.5%": np.percentile(v, 2.5),
                             "97.5%": np.percentile(v, 97.5)} for k, v in out.items()}).T
