# Step 1: Data cleaning and preprocessing
# Reads the raw CSV, cleans it, and writes the clean file, a cleaning log and a data dictionary.

import json
import numpy as np
import pandas as pd
from Config import (BASE_FILE, CLEAN_FILE, LOG_FILE, DICT_FILE, TARGET,
                    AGE_MIN, AGE_MAX, LOGIN_PLACEHOLDER, CAT_COLS,
                    NUM_IMPUTE_COLS, NON_NEGATIVE_COLS, IQR_CAP_COLS)

df = pd.read_csv(BASE_FILE)
log = {"rows_raw": int(len(df))}
print("Rows, columns:", df.shape)

# ---------- 1. Missing values and duplicates (before cleaning) ----------
missing = df.isnull().sum()
print("\nMissing values per column:")
print(missing[missing > 0])
log["missing_values_total"] = int(missing.sum())
log["duplicate_rows"] = int(df.duplicated().sum())
log["duplicate_customer_ids"] = int(df["customer_id"].duplicated().sum())
print("Duplicate rows:", log["duplicate_rows"])
print("Duplicate customer_id:", log["duplicate_customer_ids"])

# ---------- 2. Remove duplicates ----------
df_clean = df.drop_duplicates().copy()

# ---------- 3. Invalid / inconsistent data ----------
# 3a. Placeholder 999 in days_since_last_login -> blank (imputed later)
n = int((df_clean["days_since_last_login"] == LOGIN_PLACEHOLDER).sum())
log["login_placeholder_999"] = n
df_clean.loc[df_clean["days_since_last_login"] == LOGIN_PLACEHOLDER,
             "days_since_last_login"] = np.nan

# 3b. Negative values -> blank (imputed later)
for col in NON_NEGATIVE_COLS:
    bad = int((df_clean[col] < 0).sum())
    log[f"negative_{col}"] = bad
    if bad:
        print(f"Negative values in '{col}': {bad} -> set to blank")
        df_clean.loc[df_clean[col] < 0, col] = np.nan

# 3c. Age outside valid range -> drop row
before = len(df_clean)
df_clean = df_clean[df_clean["age"].between(AGE_MIN, AGE_MAX)]
log["dropped_invalid_age"] = int(before - len(df_clean))

# 3d. Target not 0/1 or blank -> drop row (never impute the target)
before = len(df_clean)
df_clean = df_clean[df_clean[TARGET].isin([0, 1])]
log["dropped_invalid_target"] = int(before - len(df_clean))

# 3e. Binary flags must be 0/1
for col in ["has_savings_goal", "auto_save_enabled"]:
    log[f"invalid_flag_{col}"] = int((~df_clean[col].isin([0, 1])).sum())

# 3f. Logical inconsistency: zero transactions but spend > 0 (reported, not changed)
log["zero_txn_but_spend"] = int(((df_clean["monthly_transactions"] == 0) &
                                 (df_clean["monthly_spend_inr"] > 0)).sum())

df_clean = df_clean.copy()

# ---------- 4. Handle missing values ----------
for col in CAT_COLS:
    df_clean[col] = df_clean[col].fillna("Unknown")

for col in NUM_IMPUTE_COLS:
    df_clean[col + "_missing"] = df_clean[col].isnull().astype(int)   # flag first
    df_clean[col] = df_clean[col].fillna(df_clean[col].median())      # then fill

for col in ["failed_payments_6m", "days_since_last_login"]:
    df_clean[col] = df_clean[col].round().astype(int)

# ---------- 5. Standardise text categories ----------
for col in ["region", "employment_type", "app_plan", "risk_segment"]:
    df_clean[col] = df_clean[col].astype(str).str.strip()

# ---------- 6. Outliers (IQR method) ----------
# Skewed money/recency columns are capped at the IQR bounds; originals kept as *_raw.
for col in IQR_CAP_COLS:
    q1, q3 = df_clean[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    lower, upper = max(q1 - 1.5 * iqr, 0), q3 + 1.5 * iqr   # these fields cannot be negative
    n_out = int(((df_clean[col] < lower) | (df_clean[col] > upper)).sum())
    log[f"iqr_outliers_{col}"] = n_out
    log[f"iqr_bounds_{col}"] = [round(float(lower), 2), round(float(upper), 2)]
    df_clean[col + "_raw"] = df_clean[col]
    df_clean[col] = df_clean[col].clip(lower, upper)
    if col == "days_since_last_login":
        df_clean[col] = df_clean[col].round().astype(int)
    print(f"{col}: {n_out} outliers ({n_out / len(df_clean):.1%}) capped to "
          f"[{lower:.0f}, {upper:.0f}]")

# ---------- 7. Final checks ----------
log["rows_clean"] = int(len(df_clean))
log["missing_after_cleaning"] = int(df_clean.isnull().sum().sum())
log["duplicates_after_cleaning"] = int(df_clean.duplicated().sum())
log["churn_rate"] = round(float(df_clean[TARGET].mean()), 4)

print("\nMissing values after cleaning:", log["missing_after_cleaning"])
print("Duplicates after cleaning:", log["duplicates_after_cleaning"])
print("\nData types:")
print(df_clean.dtypes)

# ---------- 8. Save outputs ----------
df_clean.to_csv(CLEAN_FILE, index=False)
LOG_FILE.write_text(json.dumps(log, indent=2))

descriptions = {
    "customer_id": "Unique customer ID",
    "age": "Age in years",
    "region": "Metro / Tier 1 / Tier 2 / Rural",
    "employment_type": "Employment category (blank filled with Unknown)",
    "annual_income_inr": "Annual income in INR (median-filled, IQR-capped)",
    "account_tenure_months": "Months the account has been held",
    "app_plan": "Basic / Plus / Premium (blank filled with Unknown)",
    "risk_segment": "Low / Medium / High",
    "monthly_transactions": "Transactions per month",
    "monthly_spend_inr": "Monthly spend in INR (median-filled, IQR-capped)",
    "average_balance_inr": "Average balance in INR (median-filled, IQR-capped)",
    "failed_payments_6m": "Failed payments in last 6 months",
    "support_tickets_6m": "Support tickets in last 6 months",
    "days_since_last_login": "Days since last app login (999 placeholder removed)",
    "has_savings_goal": "1 = has a savings goal",
    "auto_save_enabled": "1 = auto-save on",
    "churn_90d": "Target: 1 = churned within 90 days",
}
dictionary = pd.DataFrame({
    "column": df_clean.columns,
    "dtype": [str(t) for t in df_clean.dtypes],
    "n_unique": [df_clean[c].nunique() for c in df_clean.columns],
    "description": [descriptions.get(
        c, "Flag: value was blank before imputation" if c.endswith("_missing")
        else "Original value before IQR capping" if c.endswith("_raw") else "")
        for c in df_clean.columns],
})
dictionary.to_csv(DICT_FILE, index=False)

print(f"\nSaved:\n  {CLEAN_FILE}\n  {LOG_FILE}\n  {DICT_FILE}")
