# Results (from our runs)

All numbers come from the project notebook / scripts, seed 42, stratified 80/20 split, 1,409 test customers (26.5% churn). Hyper-parameters and thresholds were chosen with cross-validation on the training set only.

## 1. Test-set performance (original models)

| Model | Threshold | ROC-AUC | PR-AUC | F1 | Precision | Recall | Accuracy |
|---|---|---|---|---|---|---|---|
| Dummy (prior) | 0.50 | 0.500 | 0.265 | 0.000 | 0.000 | 0.000 | 0.735 |
| Logistic Regression | 0.50 | 0.841 | 0.628 | 0.601 | 0.654 | 0.556 | 0.804 |
| Logistic Regression | 0.32 (F1) | 0.841 | 0.628 | 0.613 | 0.531 | 0.725 | 0.757 |
| Random Forest | 0.50 | 0.847 | 0.658 | 0.584 | 0.673 | 0.516 | 0.805 |
| Random Forest | 0.325 (F1) | 0.847 | 0.658 | 0.638 | 0.549 | 0.762 | 0.771 |
| **XGBoost** | 0.50 | 0.849 | 0.667 | 0.586 | 0.668 | 0.521 | 0.804 |
| **XGBoost** | 0.33 (F1) | 0.849 | 0.667 | **0.629** | 0.549 | **0.738** | 0.769 |
| **XGBoost** | 0.49 (accuracy) | 0.849 | 0.667 | 0.598 | 0.666 | 0.543 | **0.806** |

Confusion matrix, XGBoost at 0.33: TN 808, FP 227, FN 98, TP 276.

**Bootstrap 95% CIs (XGBoost, thr 0.33):** ROC-AUC 0.849 [0.828, 0.870]; PR-AUC 0.667 [0.615, 0.714]; F1 0.628 [0.590, 0.664].

## 2. Accuracy-improvement study

Training out-of-fold comparison (5-fold):

| Model | OOF ROC-AUC | OOF log-loss | OOF acc @0.5 | OOF acc @best thr |
|---|---|---|---|---|
| Average ensemble | 0.8503 | 0.4102 | 0.8099 | 0.8101 |
| XGBoost (log-loss tuned) | 0.8497 | 0.4110 | 0.8065 | 0.8090 |
| Stacked ensemble | 0.8496 | 0.4184 | 0.8078 | 0.8087 |
| LightGBM | 0.8496 | 0.4112 | 0.8074 | 0.8083 |
| XGBoost (v1) | 0.8497 | 0.4110 | 0.8058 | 0.8072 |
| Logistic Regression | 0.8458 | 0.4165 | 0.8033 | 0.8064 |
| CatBoost | 0.8473 | 0.4131 | 0.8056 | 0.8056 |
| Random Forest | 0.8471 | 0.4144 | 0.8009 | 0.8042 |

Test accuracy of the model selected on training data (average ensemble): 0.8048 vs XGBoost 0.8062; paired-bootstrap difference -0.0014, 95% CI [-0.0085, +0.0064] (not distinguishable from zero). Test accuracy 95% CI of the selected model: [0.7835, 0.8240]; 85% lies outside it.

Engineered features (3x5-fold CV): accuracy 0.8046 -> 0.8052, ROC-AUC 0.8500 -> 0.8488 (no gain, not adopted).

Class-imbalance handling (5-fold OOF, best-F1 threshold): baseline F1 0.640 / ROC-AUC 0.850; `scale_pos_weight` 0.640 / 0.849; SMOTE 0.638 / 0.842; balanced RF 0.641 / 0.848; balanced logistic regression 0.638 / 0.846. No variant beat the baseline, so threshold tuning alone was kept.

## 3. Explanations

* Top-5 features by mean |SHAP|: `Contract_Month-to-month`, `tenure`, `InternetService_Fiber optic`, `Contract_Two year`, `MonthlyCharges`. Merged over one-hot groups the top three are Contract, tenure, InternetService.
* Rank agreement between gain, permutation and SHAP (Spearman): gain-permutation 0.86, gain-SHAP 0.84, permutation-SHAP 0.94.
* SHAP vs LIME on 40 random customers: mean top-5 Jaccard overlap 0.60. LIME top-5 sets were identical across 10 random seeds for the confident-churn case (Jaccard 1.00).

### Local cases (XGBoost, threshold 0.33)

| Case | P(churn) | Actual | tenure | Monthly | Contract | Fiber | TechSupport | E-check |
|---|---|---|---|---|---|---|---|---|
| A. True positive | 0.897 | churn | 1 | 95.10 | month-to-month | yes | no | yes |
| B. True negative | 0.012 | stay | 72 | 23.75 | two year | no | no | no |
| C. False negative | 0.322 | churn | 54 | 111.10 | month-to-month | yes | yes | yes |
| D. False positive | 0.837 | stay | 2 | 84.05 | month-to-month | yes | no | yes |
| E. Borderline | 0.330 | stay | 1 | 19.45 | month-to-month | no | no | yes |

SHAP additivity check: max error 2.9e-06; base value (average log-odds) -1.026. SHAP vs LIME over 40 random customers: top-5 Jaccard 0.60, sign agreement 1.00; LIME stability over 10 seeds 1.00.

### Association vs causation experiments
* Retraining without `tenure`: ROC-AUC 0.8492 -> 0.8482; mean |SHAP| of `TotalCharges` 0.160 -> 0.433 (+171%), `Contract_Month-to-month` 0.503 -> 0.551, `InternetService_Fiber optic` 0.291 -> 0.319.
* Counterfactual input edit (month-to-month -> two-year, n = 773): mean predicted P(churn) 0.427 -> 0.094 (-0.333). Model sensitivity only.

## 4. Published context

Leakage-free studies on the same IBM Telco data report ROC-AUC about 0.83-0.85 and F1 about 0.63, e.g. a tuned CatBoost with threshold optimisation: accuracy 77.7%, recall 73.5%, F1 0.637, ROC-AUC 0.840 (arXiv:2607.10260); AUC band 0.831-0.841 across models (arXiv:2608.26151). Our F1-threshold operating point (accuracy 76.9%, recall 73.8%, F1 0.629, ROC-AUC 0.849) is in line with these.
