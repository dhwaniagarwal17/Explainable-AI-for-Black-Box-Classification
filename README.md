# Explainable AI for Black-Box Classification: Telco Customer Churn

*Project 9. Global and local explanations of a tree-based churn model, without confusing association with causation.*

**Team:** `<names>` &nbsp;|&nbsp; **Course:** `<course / instructor>` &nbsp;|&nbsp; **Date:** `<date>`

## Overview
We predict customer churn on the IBM Telco dataset (7,043 customers, 26.5% churn) and study **how different explanation methods describe the model's decisions**, and where they disagree or mislead. A tuned XGBoost model is explained globally (gain, permutation importance, SHAP) and locally (SHAP and LIME on five hand-picked customers). We then compare the methods quantitatively and show, with three small experiments, why none of this supports causal claims.

| Requirement from the brief | Where it is |
|---|---|
| Preprocessing + tree-based model | `src/churn_xai/data.py`, `features.py`, `models.py` |
| Baseline classifier | dummy + logistic regression (`models.py`) |
| Global explanations (importance / SHAP) | `explain.py`, figures 03-08 |
| >= 3 local explanations (SHAP/LIME) | five cases, figures 09-10 |
| Compare explanations, discuss limitations | `compare_shap_lime`, `docs/limitations.md` |
| F1, ROC-AUC / PR-AUC | `reports/RESULTS.md` |
| Required visualisations | `reports/figures/` |

## Headline results (held-out test set, 1,409 customers)
| XGBoost operating point | Threshold | F1 | Recall | Precision | Accuracy | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|
| Churn detection (F1-optimal) | 0.33 | **0.629** | 0.738 | 0.549 | 0.769 | 0.849 | 0.667 |
| Accuracy-optimal | 0.49 | 0.598 | 0.543 | 0.666 | **0.806** | 0.849 | 0.667 |

95% bootstrap CIs: ROC-AUC [0.828, 0.870], PR-AUC [0.615, 0.714], F1 [0.590, 0.664]. Thresholds were chosen on out-of-fold *training* predictions; the test set was used once.

**About the accuracy.** Always predicting "stay" scores 73.5%. Eight model variants (logistic regression, random forest, XGBoost, tuned XGBoost, LightGBM, CatBoost, voting and stacked ensembles), engineered features, class weighting and SMOTE all landed at 80.0-81.0% cross-validated accuracy, statistically indistinguishable from each other (paired bootstrap difference -0.14 points, 95% CI -0.85 to +0.64). The 95% CI of test accuracy is [78.4%, 82.4%]. The data, not the model, is the limit. See `reports/RESULTS.md` and `docs/viva_questions.md`.

![Model performance](reports/figures/02_model_performance.png)

## Explanation findings
* **What matters:** contract type, tenure, fiber-optic internet and monthly charges (top-5 by mean |SHAP|). Gain, permutation importance and SHAP rank features consistently (Spearman 0.84-0.94).
* **SHAP vs LIME:** on 40 random customers their top-5 feature sets overlap with mean Jaccard 0.60. LIME's top-5 was stable across 10 seeds for the confident-churn case.
* **Not causal:** retraining without `tenure` shifts credit onto correlated features; "set contract to two-year" edits measure model sensitivity, not a treatment effect.

![SHAP summary](reports/figures/04_shap_beeswarm.png)
![SHAP local](reports/figures/09_shap_local_A.png)
![LIME local](reports/figures/10_lime_local_A.png)

> Figures appear after you run the pipeline (or copy them from the notebook run into `reports/figures/`).

## Repository layout
```
telco-churn-xai/
├── notebooks/01_full_analysis.ipynb   full narrative analysis (every table and figure)
├── src/churn_xai/                     reusable package (data, features, models, evaluate, explain)
├── scripts/run_pipeline.py            train + evaluate + save model, metrics, performance figure
├── scripts/run_explanations.py        SHAP / LIME / permutation explanations and comparison
├── tests/                             unit tests for cleaning, features, metrics, helpers
├── docs/                              methodology, limitations, viva questions
├── reports/RESULTS.md                 all result tables
├── reports/figures/                   generated figures
├── data/                              dataset instructions (CSV not committed)
└── requirements.txt, Makefile, LICENSE
```

## Quick start
```bash
git clone <your-repo-url> && cd telco-churn-xai
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m pytest -q                  # unit tests
python scripts/run_pipeline.py       # about 5-15 min (hyper-parameter search)
python scripts/run_explanations.py   # SHAP + LIME figures and comparison
```
Or open `notebooks/01_full_analysis.ipynb` in Jupyter / Google Colab (first cell: `!pip install -q shap lime xgboost lightgbm catboost`) and Run all.

## Method in brief
Deterministic preprocessing, stratified 80/20 split, hyper-parameters and thresholds from training-set cross-validation, single test evaluation, bootstrap CIs. Full details: [`docs/methodology.md`](docs/methodology.md). Limitations: [`docs/limitations.md`](docs/limitations.md).

## References
* Lundberg & Lee, *A Unified Approach to Interpreting Model Predictions* (SHAP), NeurIPS 2017.
* Ribeiro, Singh & Guestrin, *"Why Should I Trust You?"* (LIME), KDD 2016.
* Chen & Guestrin, *XGBoost: A Scalable Tree Boosting System*, KDD 2016.
* Published results on the IBM Telco data used for context: arXiv:2607.10260 and arXiv:2608.26151.

## License
MIT, see `LICENSE`.
