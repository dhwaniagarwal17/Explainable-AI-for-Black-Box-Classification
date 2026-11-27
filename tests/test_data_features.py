import numpy as np

from churn_xai import data, features


def test_clean_fills_blank_total_charges_with_zero(raw_df):
    df = data.clean(raw_df)
    assert df["TotalCharges"].isna().sum() == 0
    assert (df.loc[raw_df["tenure"] == 0, "TotalCharges"] == 0).all()
    assert "customerID" not in df.columns
    assert set(df["Churn"].unique()) <= {0, 1}


def test_prepare_is_numeric_and_has_no_redundant_levels(raw_df):
    X, y = features.prepare(data.clean(raw_df))
    assert len(X) == len(y)
    assert all(np.issubdtype(t, np.number) for t in X.dtypes)
    assert "Churn" not in X.columns
    assert not any("No internet service" in c or "No phone service" in c for c in X.columns)
    assert {"NumAddons", "IsMale", "Contract_Month-to-month"} <= set(X.columns)


def test_group_of_maps_onehot_back_to_variable():
    assert features.group_of("Contract_Two year") == "Contract"
    assert features.group_of("PaymentMethod_Electronic check") == "PaymentMethod"
    assert features.group_of("tenure") == "tenure"


def test_split_is_stratified_and_disjoint(raw_df):
    X, y = features.prepare(data.clean(raw_df))
    X_tr, X_te, y_tr, y_te = features.split(X, y)
    assert abs(y_tr.mean() - y_te.mean()) < 0.03
    assert set(X_tr.index).isdisjoint(X_te.index)
