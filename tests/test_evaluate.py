import numpy as np

from churn_xai import evaluate as ev


def _toy():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 500)
    p = np.clip(0.5 * y + rng.normal(0.25, 0.2, 500), 0.01, 0.99)
    return y, p


def test_metrics_contains_expected_keys_and_ranges():
    y, p = _toy()
    m = ev.metrics(y, p, 0.5, "toy")
    for k in ["ROC-AUC", "PR-AUC", "F1", "Precision", "Recall", "Accuracy"]:
        assert 0.0 <= m[k] <= 1.0
    assert m["ROC-AUC"] > 0.7


def test_best_threshold_is_inside_grid_and_not_worse_than_default():
    from sklearn.metrics import f1_score
    y, p = _toy()
    t, s = ev.best_threshold(y, p, f1_score)
    assert 0.10 <= t <= 0.90
    assert s >= f1_score(y, p >= 0.5) - 1e-12


def test_bootstrap_ci_is_ordered():
    y, p = _toy()
    ci = ev.bootstrap_ci(y, p, 0.5, n=200)
    assert (ci["2.5%"] <= ci["mean"]).all() and (ci["mean"] <= ci["97.5%"]).all()
