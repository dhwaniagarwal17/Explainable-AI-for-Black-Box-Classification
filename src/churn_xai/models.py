"""Model builders. Heavy libraries are imported lazily so tests run without them."""
import numpy as np
from scipy.stats import loguniform, randint, uniform
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import NUM, SEED


def make_cv(n_splits=5, seed=SEED):
    return StratifiedKFold(n_splits, shuffle=True, random_state=seed)


def fit_dummy(X, y):
    return DummyClassifier(strategy="prior").fit(X, y)


def fit_logreg(X, y, cv):
    pre = ColumnTransformer([("num", StandardScaler(), NUM)], remainder="passthrough")
    pipe = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=3000))])
    s = GridSearchCV(pipe, {"clf__C": np.logspace(-3, 2, 11)}, scoring="roc_auc", cv=cv, n_jobs=-1)
    return s.fit(X, y).best_estimator_


def fit_random_forest(X, y, cv, n_iter=25):
    s = RandomizedSearchCV(
        RandomForestClassifier(random_state=SEED, n_jobs=1),
        {"n_estimators": randint(200, 700), "max_depth": randint(4, 16),
         "min_samples_leaf": randint(1, 20), "max_features": uniform(0.2, 0.6)},
        n_iter=n_iter, scoring="roc_auc", cv=cv, random_state=SEED, n_jobs=-1)
    return s.fit(X, y).best_estimator_


def fit_xgboost(X, y, cv, n_iter=60):
    """The tuned XGBoost model that is explained with SHAP and LIME."""
    import xgboost as xgb
    base = xgb.XGBClassifier(objective="binary:logistic", eval_metric="logloss",
                             tree_method="hist", random_state=SEED, n_jobs=1)
    space = {"n_estimators": randint(100, 700), "max_depth": randint(2, 7),
             "learning_rate": loguniform(0.01, 0.2), "subsample": uniform(0.6, 0.4),
             "colsample_bytree": uniform(0.5, 0.5), "min_child_weight": randint(1, 10),
             "reg_lambda": loguniform(0.5, 20), "gamma": uniform(0, 2)}
    s = RandomizedSearchCV(base, space, n_iter=n_iter, scoring="roc_auc", cv=cv,
                           random_state=SEED, n_jobs=-1, verbose=1)
    return s.fit(X, y).best_estimator_
