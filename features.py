# Shared feature definitions. Used by Model.py (training) and app.py (Streamlit)
# so both apply exactly the same transformations.

import pandas as pd

CAT_FEATURES = ["region", "employment_type", "app_plan", "risk_segment"]

BASE_NUM_FEATURES = [
    "age", "annual_income_inr", "account_tenure_months", "monthly_transactions",
    "monthly_spend_inr", "average_balance_inr", "failed_payments_6m",
    "support_tickets_6m", "days_since_last_login", "has_savings_goal",
    "auto_save_enabled",
]
ENGINEERED = ["spend_per_txn", "balance_to_income", "has_failed_payment", "inactive_30d"]
NUM_FEATURES = BASE_NUM_FEATURES + ENGINEERED
ALL_FEATURES = CAT_FEATURES + NUM_FEATURES

CAP_COLS = ["annual_income_inr", "monthly_spend_inr",
            "average_balance_inr", "days_since_last_login"]

# Allowed category values (also used for the Streamlit dropdowns)
CATEGORY_OPTIONS = {
    "region": ["Metro", "Tier 1", "Tier 2", "Rural"],
    "employment_type": ["Salaried", "Self-employed", "Gig/Contract",
                        "Unemployed", "Student", "Unknown"],
    "app_plan": ["Basic", "Plus", "Premium", "Unknown"],
    "risk_segment": ["Low", "Medium", "High"],
}


def add_engineered(df: pd.DataFrame) -> pd.DataFrame:
    """Add the derived features. Expects the base columns to be present."""
    df = df.copy()
    df["spend_per_txn"] = df["monthly_spend_inr"] / (df["monthly_transactions"] + 1)
    df["balance_to_income"] = df["average_balance_inr"] / df["annual_income_inr"].clip(lower=1)
    df["has_failed_payment"] = (df["failed_payments_6m"] > 0).astype(int)
    df["inactive_30d"] = (df["days_since_last_login"] > 30).astype(int)
    return df


def apply_caps(df: pd.DataFrame, caps: dict) -> pd.DataFrame:
    """Clip raw values to the IQR bounds learned during cleaning."""
    df = df.copy()
    for col in CAP_COLS:
        lo, hi = caps[col]
        df[col] = df[col].clip(lo, hi)
    return df
