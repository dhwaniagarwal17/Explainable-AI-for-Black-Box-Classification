# Figure index

| File | What it shows |
|---|---|
| `01_eda.png` | Churn rate by contract, internet service and payment method; tenure distribution by outcome (associations only) |
| `02_model_performance.png` | ROC and precision-recall curves for the three models; XGBoost confusion matrix at threshold 0.33 |
| `03_shap_global_bar.png` | Global SHAP importance (mean absolute SHAP value, log-odds) |
| `04_shap_beeswarm.png` | SHAP summary plot: per-customer attributions coloured by feature value |
| `05_shap_grouped.png` | SHAP importance with one-hot columns merged back to their variable |
| `06_dep_tenure.png`, `07_dep_monthly.png` | SHAP dependence plots (the model's response, not a causal curve) |
| `08_global_method_comparison.png` | Gain vs permutation importance vs SHAP, each scaled to its maximum |
| `09_shap_local_A..E.png` | SHAP waterfall plots for the five selected customers |
| `10_lime_local_A..E.png` | LIME explanations for the same five customers |
| `11_correlations.png` | Spearman correlations between top features (why importance is not causal effect) |

Cases: A confident true positive, B confident true negative, C false negative, D false positive, E borderline.
