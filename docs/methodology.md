# Methodology

## Pipeline
1. **Cleaning** (`data.py`): `TotalCharges` blanks (11 customers, all tenure 0) are filled with 0; `customerID` dropped; target encoded 0/1.
2. **Features** (`features.py`): redundant "No internet/phone service" levels merged into "No"; Yes/No columns to 0/1; one-hot for `InternetService`, `Contract`, `PaymentMethod`; one engineered feature `NumAddons`. These steps learn nothing from the data, so doing them before the split does not leak.
3. **Split:** stratified 80/20, seed 42. The test set is used once.
4. **Models:** dummy (prior), logistic regression, random forest, tuned XGBoost (randomised search, 5-fold CV, ROC-AUC). XGBoost is the model that is explained.
5. **Threshold:** chosen from out-of-fold *training* predictions (F1-optimal for churn detection; accuracy-optimal as a second operating point).
6. **Evaluation:** F1, ROC-AUC, PR-AUC, precision, recall, accuracy; bootstrap 95% CIs.
7. **Global explanations:** XGBoost gain, permutation importance (test ROC-AUC drop), SHAP mean |value| (also merged over one-hot groups), dependence plots.
8. **Local explanations:** five informative customers (confident TP, confident TN, false negative, false positive, borderline) explained with SHAP waterfalls and LIME.
9. **Comparison:** rank correlation of the three global rankings; SHAP vs LIME top-5 overlap and sign agreement over 40 random customers; LIME stability over 10 seeds.
10. **Association vs causation:** correlated features, retraining without `tenure`, and why input-edit "counterfactuals" are model sensitivity, not treatment effects.

## Leakage controls
* Hyper-parameters, thresholds, ensemble weights and model choice use training-set cross-validation only.
* The model reported as "best" is chosen on training out-of-fold accuracy, never on test accuracy.
* Resampling (SMOTE) was only ever evaluated inside cross-validation folds.

## Metrics note
Churn is imbalanced (about 27% positive). A model that always predicts "stay" scores 73.5% accuracy, so F1, PR-AUC and recall are the headline metrics. Predictive scores are context for the explanations, not a measure of explanation quality.
