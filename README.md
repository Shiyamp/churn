Savings Account Churn Prediction (NBFC / FinTech)

Predicts which savings-account customers are likely to churn within the next 90 days, so that a retention team can contact the right customers first. The project covers data cleaning, exploratory analysis, model training, threshold selection and a Streamlit web app.

Project goals
Clean and validate the customer dataset.
Understand who churns and why, using exploratory data analysis (EDA).
Build a model that ranks customers by churn risk, handling the heavy class imbalance.
Choose a decision threshold using business costs, not just a default 0.5.
Provide an app where a team can score a customer and view a risk report.
Dataset

fintech_savings_dormancy.csv: 100,000 customers, 17 columns, with a binary target churn_90d (1 = churned within 90 days).

Group	Columns
Demographics	age, region, employment_type, annual_income_inr
Account	account_tenure_months, app_plan, risk_segment, has_savings_goal, auto_save_enabled
Balances and spend	average_balance_inr, monthly_spend_inr, monthly_transactions
Engagement and risk	days_since_last_login, failed_payments_6m, support_tickets_6m
Target	churn_90d

The overall churn rate is 5.0% (about 19 retained customers for every churner), so accuracy alone is not a useful metric.

The dataset is not included in this repository. Place your copy at data/fintech_savings_dormancy.csv.

Project structure
churn/
├── Config.py          # paths, cleaning rules, split sizes, business-cost settings
├── Read.py            # Step 1: data cleaning
├── EDA_Final.py       # Step 2: exploratory data analysis
├── features.py        # shared feature definitions (used by Model.py and app.py)
├── Model.py           # Step 3: training, evaluation, threshold, risk report
├── app.py             # Step 4: Streamlit app
├── requirements.txt
├── data/              # raw CSV goes here (not tracked)
├── models/            # saved model (churn_model.joblib)
└── outputs/           # charts, tables, metrics, risk report
How to run
bash
pip install -r requirements.txt
python Read.py            # clean the data
python EDA_Final.py       # EDA tables and charts
python Model.py           # train, evaluate, save model and risk report
streamlit run app.py      # launch the app

Run the steps in this order, because each one reads the output of the previous step. Config.py and features.py are imported by the other scripts and are not run directly.

Methodology
1. Data cleaning (Read.py)
Checked missing values and duplicates (no duplicate rows or repeated customer IDs).
Missing values: categorical blanks filled with "Unknown"; numeric blanks filled with the median, with a _missing flag column added before filling.
Invalid values: ages of 0, 110 and 125 (150 rows) removed; the placeholder value 999 in days_since_last_login treated as missing; negative-value and 0/1 flag checks applied.
Outliers detected with the IQR method. Skewed money and recency columns are capped at the IQR bounds, with the original values kept in _raw columns. Count columns such as failed payments are kept as they are.
A cleaning log and a data dictionary are written to data/clean/.
2. Exploratory analysis (EDA_Final.py)

Overall churn rate, churn by demographic and account attributes, balance and engagement bands, churned vs not-churned comparisons, and a correlation matrix. Charts are saved to outputs/charts/.

3. Modelling (Model.py)
Stratified split: 80% train+validation / 20% test, with a further 20% of the training part held out as a validation set.
One-hot encoding for categoricals, standard scaling for numerics, and four derived features (spend_per_txn, balance_to_income, has_failed_payment, inactive_30d).
Class imbalance handled with class weights.
Three models compared on the validation set: Logistic Regression, Random Forest and Extra Trees. The best is chosen by PR-AUC.
The decision threshold is chosen on the validation set by maximising business net benefit (retention value minus campaign cost). The cost assumptions are set in Config.py and should be replaced with real figures.
Final performance is reported once, on the untouched test set.
Key findings

EDA

Customers with 3 or more failed payments churn at about 25%, against about 3.5% for customers with none.
Customers with 31 to 60 days since their last login churn at about 12%, against about 4% for those active within a week.
New accounts (0 to 12 months) churn at about 8.6%, against about 2.7% for accounts over four years old.
The existing High risk segment churns at about 12%, against about 3.5% for Low.
Region, age, income and balance show little difference in churn.
The strongest single correlation with churn is about 0.16 (failed_payments_6m), so churn depends on a combination of signals, not one variable.

Model comparison (validation set, threshold 0.5)

Model	Precision	Recall	F1	ROC-AUC	PR-AUC
Logistic Regression	0.104	0.657	0.180	0.745	0.174
Random Forest	0.171	0.288	0.215	0.718	0.155
Extra Trees	0.119	0.446	0.188	0.711	0.157

Final test results: Logistic Regression, threshold 0.59

Accuracy	Precision	Recall	F1	ROC-AUC	PR-AUC
0.816	0.134	0.493	0.211	0.734	0.201

The PR-AUC of 0.20 compares with a no-skill baseline of 0.05 (the churn rate). On the test set, customers in the High risk band churned at about 13.4%, Medium at about 3.9% and Low at about 1.6%, so the model separates customer risk reasonably well even though absolute precision is modest.

Streamlit app
Predict: enter a customer profile and get a risk score, a risk category and a suggested action.
Insights: churn patterns and EDA charts.
Model performance: the comparison tables, ROC and PR curves, and the confusion matrix.
Risk report: filterable list of customers by risk category, with CSV download.
Limitations
The model uses class weights, so the predicted probabilities are inflated relative to the true 5% base rate. Treat them as risk scores and rank customers by them, rather than reading them as exact probabilities.
Performance is moderate (ROC-AUC about 0.73). Adding richer behavioural data, such as transaction trends over time, would likely help more than tuning the model.
Imputation medians and IQR caps were calculated on the full dataset before the split. The effect is small at this data size, but a stricter pipeline would fit them on the training data only.
The business-cost values in Config.py are placeholders and directly change the chosen threshold.
The data appears to be synthetic or anonymised. Results should be re-validated on real customer data before any production use.
Tech stack

Python 3.12, pandas, NumPy, scikit-learn, matplotlib, joblib, Streamlit.
