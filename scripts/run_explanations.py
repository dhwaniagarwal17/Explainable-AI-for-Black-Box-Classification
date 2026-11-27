"""Global (gain, permutation, SHAP) and local (SHAP, LIME) explanations of the saved XGBoost model.

Run after scripts/run_pipeline.py.   Usage:  python scripts/run_explanations.py
Outputs figures to reports/figures/ and tables to reports/results/.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib
import numpy as np
import pandas as pd

from churn_xai import config as C
from churn_xai import data, explain as ex, features


def main():
    C.FIG_DIR.mkdir(parents=True, exist_ok=True); C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    model = joblib.load(C.MODEL_DIR / "xgb.joblib")
    thr = json.loads((C.MODEL_DIR / "thresholds.json").read_text())["f1"]

    X, y = features.prepare(data.clean(data.load_raw()))
    X_tr, X_te, y_tr, y_te = features.split(X, y)          # same seed -> same split as training
    cols = list(X_te.columns)

    sv, err = ex.compute_shap(model, X_te)
    print(f"SHAP additivity error: {err:.2e} (should be ~0)")
    ex.plot_global_shap(sv, cols)

    imp = ex.compare_global(model, sv, X_te, y_te)
    imp.sort_values("mean|SHAP|", ascending=False).round(4).to_csv(C.RESULTS_DIR / "global_importance.csv")
    rank_corr = imp.rank(ascending=False).corr(method="spearman").round(3)
    rank_corr.to_csv(C.RESULTS_DIR / "global_rank_correlation.csv"); print(rank_corr)
    print("Top-5 by mean|SHAP|:", imp["mean|SHAP|"].sort_values(ascending=False).head(5).index.tolist())

    proba = model.predict_proba(X_te)[:, 1]
    cases = ex.pick_cases(proba, y_te.values, thr)
    ex.plot_local_shap(sv, cases, proba, y_te.values)
    lime_res = ex.plot_local_lime(ex.make_lime(X_tr), model, X_te, cases, proba)

    lines = []
    for k, i in cases.items():
        s = ex.top_k(pd.Series(sv.values[i], index=cols)); l = ex.top_k(ex.lime_series(lime_res[k], cols))
        lines.append(f"{k} | P(churn)={proba[i]:.2f} | actual={y_te.values[i]}\n  SHAP: "
                     + ", ".join(f"{a} {b:+.2f}" for a, b in s.items()) + "\n  LIME: "
                     + ", ".join(f"{a} {b:+.3f}" for a, b in l.items()))
    (C.RESULTS_DIR / "local_cases.txt").write_text("\n\n".join(lines)); print("\n\n".join(lines))

    jac, sign = ex.compare_shap_lime(sv, model, X_tr, X_te)
    stab = ex.lime_stability(model, X_tr, X_te, cases["A. True positive (confident churn)"])
    summary = {"shap_vs_lime_top5_jaccard": round(jac, 3), "sign_agreement": round(sign, 3),
               "lime_seed_stability_jaccard": round(stab, 3)}
    (C.RESULTS_DIR / "method_comparison.json").write_text(json.dumps(summary, indent=2)); print(summary)


if __name__ == "__main__":
    main()
