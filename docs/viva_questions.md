# Likely viva questions (short answers)

**Why is accuracy only about 80%?** The majority-class baseline is 73.5%. Eight different models, engineered features, class weighting and SMOTE all land at 80.0-81.0% cross-validated accuracy, and the 95% CI of our test accuracy is about 78.4-82.4%. The signal in the data, not the model, is the limit.

**Why F1 / PR-AUC and not accuracy?** Churn is imbalanced; accuracy rewards predicting "stay". PR-AUC has a 0.27 random baseline, so it is informative.

**Why was the threshold changed from 0.5?** At 0.5 recall is about 52%. A threshold chosen on out-of-fold training predictions (0.33) raises recall to about 74% at the cost of precision and accuracy. It was never tuned on the test set.

**SHAP vs LIME?** SHAP (TreeExplainer) is exact for trees, additive (base value + sum of values = model output, checked numerically) and deterministic. LIME fits a local linear surrogate on perturbed samples, so it is approximate and sampling-dependent.

**What does additivity mean?** For each customer, the average log-odds plus the sum of that customer's SHAP values equals the model's raw log-odds output.

**Why can't we say "contract type causes churn"?** The model learns associations from observational data. Correlated features share credit, dropping `tenure` shifts importance to other columns, and editing inputs is not an intervention. Only an experiment or a causal model supports causal claims.

**Why did SMOTE / ensembles not help?** The imbalance is moderate and trees already rank customers well; weighting mainly moved the best threshold (0.33 -> 0.555) with unchanged F1. SMOTE lowered ROC-AUC (0.842 vs 0.850) and creates unrealistic fractional values in binary columns. The ensemble was statistically indistinguishable from XGBoost (paired bootstrap difference -0.14 points, 95% CI -0.85 to +0.64).

**Why were papers reporting 90%+ not matched?** Published work using this dataset with leakage-free evaluation reports ROC-AUC about 0.83-0.85 and F1 about 0.63. Much higher figures usually come from oversampling or preprocessing before the split, which we avoided. (We did not audit those specific papers.)

**Which features matter?** Contract type, tenure, fiber-optic internet and monthly charges (top-5 by mean |SHAP|); merged over one-hot groups: Contract, tenure, InternetService.
