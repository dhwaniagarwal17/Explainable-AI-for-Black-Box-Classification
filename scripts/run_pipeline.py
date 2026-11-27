"""Train baselines + tuned tree models, choose thresholds on TRAIN data, evaluate once on TEST.

Usage:  python scripts/run_pipeline.py [--n-iter-xgb 60]
Outputs: models/xgb.joblib, reports/results/metrics.csv, reports/results/bootstrap_ci.csv,
         reports/figures/02_model_performance.png
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay,
                             accuracy_score, f1_score)

from churn_xai import config as C
from churn_xai import data, evaluate as ev, features, models


def main(n_iter_xgb=60):
    for d in (C.MODEL_DIR, C.FIG_DIR, C.RESULTS_DIR):
        d.mkdir(parents=True, exist_ok=True)

    df = data.clean(data.load_raw())
    X, y = features.prepare(df)
    X_tr, X_te, y_tr, y_te = features.split(X, y)
    cv = models.make_cv()
    print(f"train {X_tr.shape}, test {X_te.shape}, churn rate {y.mean():.3f}")

    fitted = {"Dummy (prior)": models.fit_dummy(X_tr, y_tr),
              "Logistic Regression": models.fit_logreg(X_tr, y_tr, cv),
              "Random Forest": models.fit_random_forest(X_tr, y_tr, cv),
              "XGBoost": models.fit_xgboost(X_tr, y_tr, cv, n_iter=n_iter_xgb)}

    rows, thr_f1, thr_acc, proba = [], {}, {}, {}
    for name, m in fitted.items():
        proba[name] = m.predict_proba(X_te)[:, 1]
        rows.append(ev.metrics(y_te, proba[name], 0.5, name))
        if name != "Dummy (prior)":                      # thresholds from OUT-OF-FOLD train predictions
            oof = ev.oof_proba(m, X_tr, y_tr, cv)
            thr_f1[name], _ = ev.best_threshold(y_tr, oof, f1_score)
            thr_acc[name], _ = ev.best_threshold(y_tr, oof, accuracy_score)
            rows.append(ev.metrics(y_te, proba[name], thr_f1[name], f"{name} (F1 thr)"))
            rows.append(ev.metrics(y_te, proba[name], thr_acc[name], f"{name} (accuracy thr)"))
    table = pd.DataFrame(rows).set_index("Model").round(4)
    table.to_csv(C.RESULTS_DIR / "metrics.csv")
    print(table)

    ev.bootstrap_ci(y_te, proba["XGBoost"], thr_f1["XGBoost"]).round(4).to_csv(C.RESULTS_DIR / "bootstrap_ci.csv")

    joblib.dump(fitted["XGBoost"], C.MODEL_DIR / "xgb.joblib")
    (C.MODEL_DIR / "thresholds.json").write_text(json.dumps(
        {"f1": thr_f1["XGBoost"], "accuracy": thr_acc["XGBoost"]}, indent=2))

    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    for n in ["Logistic Regression", "Random Forest", "XGBoost"]:
        RocCurveDisplay.from_predictions(y_te, proba[n], name=n, ax=ax[0])
        PrecisionRecallDisplay.from_predictions(y_te, proba[n], name=n, ax=ax[1])
    ax[0].plot([0, 1], [0, 1], "k--", lw=.8); ax[0].set_title("ROC curves (test)")
    ax[1].axhline(y_te.mean(), color="k", ls="--", lw=.8); ax[1].set_title("Precision-Recall curves (test)")
    ConfusionMatrixDisplay.from_predictions(y_te, (proba["XGBoost"] >= thr_f1["XGBoost"]).astype(int),
                                            display_labels=["Stay", "Churn"], cmap="Blues", ax=ax[2], colorbar=False)
    ax[2].set_title(f"XGBoost confusion matrix (thr={thr_f1['XGBoost']:.2f})")
    plt.tight_layout(); plt.savefig(C.FIG_DIR / "02_model_performance.png", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-iter-xgb", type=int, default=60)
    main(ap.parse_args().n_iter_xgb)
