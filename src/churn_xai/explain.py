"""Global and local explanations (SHAP, LIME, permutation importance) and their comparison."""
import itertools

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from .config import FIG_DIR, NUM, SEED
from .features import group_of


def savefig(name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close()


# ------------------------------------------------------------------ SHAP (global)
def compute_shap(model, X):
    """TreeExplainer attributions in log-odds; also verifies SHAP additivity."""
    import shap
    explainer = shap.TreeExplainer(model)
    sv = explainer(X)
    margin = model.predict(X, output_margin=True)
    err = float(np.abs(sv.values.sum(1) + sv.base_values - margin).max())
    return sv, err


def grouped_importance(sv, columns) -> pd.Series:
    """Mean |SHAP| after summing one-hot columns back to their original variable."""
    df = pd.DataFrame(sv.values, columns=columns)
    grp = pd.Series([group_of(c) for c in columns], index=columns)
    return df.T.groupby(grp).sum().T.abs().mean().sort_values(ascending=False)


def plot_global_shap(sv, columns):
    import shap
    plt.figure(); shap.plots.bar(sv, max_display=15, show=False)
    plt.title("Global SHAP importance (mean |SHAP|, log-odds)"); savefig("03_shap_global_bar")
    plt.figure(); shap.plots.beeswarm(sv, max_display=15, show=False)
    plt.title("SHAP summary (beeswarm)"); savefig("04_shap_beeswarm")
    g = grouped_importance(sv, columns).iloc[:15][::-1]
    plt.figure(figsize=(7, 6)); plt.barh(g.index, g.values, color="#4c72b0")
    plt.xlabel("mean |SHAP| (log-odds)"); plt.title("SHAP importance, one-hot groups merged")
    savefig("05_shap_grouped")
    for feat, col, nm in [("tenure", "MonthlyCharges", "06_dep_tenure"),
                          ("MonthlyCharges", "tenure", "07_dep_monthly")]:
        plt.figure(figsize=(6.5, 4.5)); shap.plots.scatter(sv[:, feat], color=sv[:, col], show=False)
        savefig(nm)


def compare_global(model, sv, X, y, n_repeats=20) -> pd.DataFrame:
    """Gain vs permutation vs mean|SHAP|; returns the table (rank correlations via .rank().corr('spearman'))."""
    perm = permutation_importance(model, X, y, scoring="roc_auc", n_repeats=n_repeats,
                                  random_state=SEED, n_jobs=-1)
    return pd.DataFrame({"gain": model.feature_importances_,
                         "permutation": perm.importances_mean,
                         "mean|SHAP|": np.abs(sv.values).mean(0)}, index=X.columns)


# ------------------------------------------------------------------ local cases
def pick_cases(proba, y_true, thr) -> dict:
    """Informative cases: confident TP, confident TN, worst FN, worst FP, borderline."""
    proba, yv = np.asarray(proba), np.asarray(y_true)
    pred = proba >= thr

    def pick(mask, fn):
        ix = np.where(mask)[0]
        return int(ix[fn(proba[ix])])

    return {"A. True positive (confident churn)": pick(pred & (yv == 1), np.argmax),
            "B. True negative (confident stay)": pick(~pred & (yv == 0), np.argmin),
            "C. False negative (missed churner)": pick(~pred & (yv == 1), np.argmax),
            "D. False positive (false alarm)": pick(pred & (yv == 0), np.argmax),
            "E. Borderline (closest to threshold)": int(np.argmin(np.abs(proba - thr)))}


def plot_local_shap(sv, cases, proba, y_true):
    import shap
    for k, i in cases.items():
        plt.figure(); shap.plots.waterfall(sv[i], max_display=12, show=False)
        plt.title(f"SHAP: {k}\nP(churn)={proba[i]:.2f}, actual={'churn' if y_true[i] else 'stay'}", fontsize=10)
        savefig(f"09_shap_local_{k[0]}")


# ------------------------------------------------------------------ LIME
def make_lime(X_train, seed=SEED):
    from lime.lime_tabular import LimeTabularExplainer
    cols = list(X_train.columns)
    return LimeTabularExplainer(X_train.values.astype(float), feature_names=cols,
                                class_names=["Stay", "Churn"],
                                categorical_features=[i for i, c in enumerate(cols) if c not in NUM],
                                discretize_continuous=True, mode="classification", random_state=seed)


def lime_explain(explainer, model, x_row, cols, num_samples=5000):
    fn = lambda a: model.predict_proba(pd.DataFrame(a, columns=cols))
    return explainer.explain_instance(np.asarray(x_row, dtype=float), fn,
                                      num_features=10, num_samples=num_samples)


def plot_local_lime(explainer, model, X_test, cases, proba):
    cols = list(X_test.columns)
    res = {}
    for k, i in cases.items():
        e = lime_explain(explainer, model, X_test.iloc[i].values, cols)
        res[k] = e
        e.as_pyplot_figure(label=1)
        plt.title(f"LIME: {k}\nP(churn)={proba[i]:.2f}", fontsize=10)
        savefig(f"10_lime_local_{k[0]}")
    return res


# ------------------------------------------------------------------ SHAP vs LIME
def top_k(series: pd.Series, k=5) -> pd.Series:
    return series.reindex(series.abs().sort_values(ascending=False).index)[:k]


def lime_series(exp, cols) -> pd.Series:
    return pd.Series({cols[j]: w for j, w in exp.as_map()[1]})


def jaccard(a, b) -> float:
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if (a | b) else 1.0


def compare_shap_lime(sv, model, X_train, X_test, n=40, num_samples=3000, seed=SEED):
    """Top-5 Jaccard overlap and sign agreement between SHAP and LIME on n random test rows."""
    cols = list(X_test.columns)
    lime = make_lime(X_train)
    rng = np.random.default_rng(seed)
    jac, sign = [], []
    for i in rng.choice(len(X_test), n, replace=False):
        s = top_k(pd.Series(sv.values[i], index=cols))
        l = top_k(lime_series(lime_explain(lime, model, X_test.iloc[i].values, cols, num_samples), cols))
        inter = set(s.index) & set(l.index)
        jac.append(jaccard(s.index, l.index))
        if inter:
            sign.append(np.mean([np.sign(s[f]) == np.sign(l[f]) for f in inter]))
    return float(np.mean(jac)), float(np.mean(sign))


def lime_stability(model, X_train, X_test, i, n_seeds=10, num_samples=3000):
    """Mean pairwise top-5 Jaccard of LIME explanations of one row across random seeds."""
    cols = list(X_test.columns)
    sets = []
    for sd in range(n_seeds):
        e = lime_explain(make_lime(X_train, sd), model, X_test.iloc[i].values, cols, num_samples)
        sets.append(set(top_k(lime_series(e, cols)).index))
    return float(np.mean([jaccard(a, b) for a, b in itertools.combinations(sets, 2)]))
