# Data

**Dataset:** IBM Telco Customer Churn (7,043 customers, 21 columns, target `Churn`).

The CSV is **not committed**. `src/churn_xai/data.py` loads it in this order:

1. a local file in this folder named `WA_Fn-UseC_-Telco-Customer-Churn.csv` or `Telco-Customer-Churn.csv`
2. an automatic download from a public GitHub mirror

To use the Kaggle copy instead, download *blastchar/telco-customer-churn* and place the CSV here.
