import numpy as np

from churn_xai import explain as ex


def test_jaccard():
    assert ex.jaccard(["a", "b"], ["a", "b"]) == 1.0
    assert ex.jaccard(["a", "b"], ["c", "d"]) == 0.0
    assert abs(ex.jaccard(["a", "b", "c"], ["b", "c", "d"]) - 0.5) < 1e-12


def test_pick_cases_returns_valid_matching_cases():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 300)
    p = np.clip(0.5 * y + rng.normal(0.25, 0.25, 300), 0.01, 0.99)
    thr = 0.4
    cases = ex.pick_cases(p, y, thr)
    assert len(cases) == 5
    a, b, c, d, e = cases.values()
    assert p[a] >= thr and y[a] == 1          # true positive
    assert p[b] < thr and y[b] == 0           # true negative
    assert p[c] < thr and y[c] == 1           # false negative
    assert p[d] >= thr and y[d] == 0          # false positive
    assert abs(p[e] - thr) == np.abs(p - thr).min()
