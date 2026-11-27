# Limitations and caveats

**SHAP**
* Attributions are in log-odds; the same value is a different probability change depending on the starting point.
* With correlated features (tenure / TotalCharges / Contract) credit is split between substitutes, so a single value is not "the effect of X".
* It explains the *model*, not the world.

**LIME**
* A local linear surrogate fitted on random perturbations; results depend on the sampling distribution, kernel width and discretisation.
* Independent perturbation of one-hot groups and correlated columns can create unrealistic customers.
* On our data its top-5 features overlapped SHAP's only partially (mean Jaccard 0.60).

**Gain / permutation importance**
* Gain is a training-time statistic biased towards continuous features; permutation importance is diluted by correlated features and evaluates on unrealistic shuffled rows.

**Association is not causation**
* Retraining without `tenure` moves importance onto correlated features while accuracy barely changes.
* Setting a customer's contract to two-year in the model input shows how the *model* responds. It is not the effect of a real contract change (selection, price, tenure, motivation are unchanged).
* Causal claims would need a randomised experiment or an explicit causal model.

**Data and evaluation**
* One dataset (7,043 rows), one provider, one time period; single train/test split, so confidence intervals are wide (F1 about +-0.04).
* `gender` and `SeniorCitizen` are protected-type attributes; proxies in other features mean a fairness audit would be needed before any deployment.
* The decision threshold should be set from business costs (retention-offer cost vs lost revenue), not F1 alone.
