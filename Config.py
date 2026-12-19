# Configuration file for the FinTech Churn Prediction project.
from pathlib import Path

# ---------- Path settings ----------
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
CLEAN_DIR = DATA_DIR / "clean"
OUT_DIR = BASE_DIR / "outputs"
CHART_DIR = OUT_DIR / "charts"

# ---------- Folder creation ----------
for folder in (CLEAN_DIR, OUT_DIR, CHART_DIR):
    folder.mkdir(parents=True, exist_ok=True)

# ---------- File settings ----------
BASE_FILE = DATA_DIR / "fintech_savings_dormancy.csv"
CLEAN_FILE = CLEAN_DIR / "fintech_savings_dormancy_clean.csv"
LOG_FILE = CLEAN_DIR / "cleaning_log.json"
DICT_FILE = CLEAN_DIR / "data_dictionary.csv"
EDA_SUMMARY_FILE = OUT_DIR / "eda_summary.txt"

# ---------- Cleaning rules ----------
TARGET = "churn_90d"
AGE_MIN, AGE_MAX = 18, 100
LOGIN_PLACEHOLDER = 999          # placeholder value found in days_since_last_login

CAT_COLS = ["employment_type", "app_plan"]                     # fill with "Unknown"
NUM_IMPUTE_COLS = ["annual_income_inr", "monthly_spend_inr", "average_balance_inr",
                   "failed_payments_6m", "days_since_last_login"]  # median + flag
NON_NEGATIVE_COLS = ["annual_income_inr", "monthly_spend_inr", "average_balance_inr",
                     "account_tenure_months", "monthly_transactions",
                     "failed_payments_6m", "support_tickets_6m", "days_since_last_login"]
IQR_CAP_COLS = ["annual_income_inr", "monthly_spend_inr",
                "average_balance_inr", "days_since_last_login"]  # skewed -> cap

# ---------- Modelling settings ----------
RANDOM_STATE = 42
TEST_SIZE = 0.20             # 80:20 train/test split (stratified)
VAL_SIZE = 0.20              # share of the training part held out for threshold selection

MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
MODEL_FILE = MODEL_DIR / "churn_model.joblib"
METRICS_FILE = OUT_DIR / "model_comparison.csv"
RISK_REPORT_FILE = OUT_DIR / "customer_risk_report.csv"

# ---------- Business assumptions for threshold optimisation (EDIT THESE) ----------
CAMPAIGN_COST_INR = 50       # cost of running a retention offer for one customer
RETENTION_VALUE_INR = 2000   # value of keeping one at-risk customer
RETENTION_SUCCESS = 0.30     # share of contacted churners the campaign actually saves
