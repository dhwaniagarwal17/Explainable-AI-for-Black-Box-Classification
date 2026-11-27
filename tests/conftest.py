import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="session")
def raw_df():
    """Small synthetic table with the real Telco schema (incl. blank TotalCharges for tenure 0)."""
    rng = np.random.default_rng(0)
    n = 400
    ten = rng.integers(0, 73, n)
    inet = rng.choice(["DSL", "Fiber optic", "No"], n)
    yn = lambda: rng.choice(["Yes", "No"], n)
    addon = lambda: np.where(inet == "No", "No internet service", rng.choice(["Yes", "No"], n))
    mc = rng.uniform(18, 118, n).round(2)
    tc = (ten * mc).round(2).astype(str)
    tc[ten == 0] = " "
    return pd.DataFrame(dict(
        customerID=range(n), gender=rng.choice(["Male", "Female"], n), SeniorCitizen=rng.integers(0, 2, n),
        Partner=yn(), Dependents=yn(), tenure=ten, PhoneService=yn(),
        MultipleLines=np.where(rng.random(n) < .1, "No phone service", yn()), InternetService=inet,
        OnlineSecurity=addon(), OnlineBackup=addon(), DeviceProtection=addon(), TechSupport=addon(),
        StreamingTV=addon(), StreamingMovies=addon(),
        Contract=rng.choice(["Month-to-month", "One year", "Two year"], n), PaperlessBilling=yn(),
        PaymentMethod=rng.choice(["Electronic check", "Mailed check", "Bank transfer (automatic)",
                                  "Credit card (automatic)"], n),
        MonthlyCharges=mc, TotalCharges=tc, Churn=rng.choice(["Yes", "No"], n, p=[.27, .73])))
