# Streamlit app: churn prediction for FinTech savings-account customers.
# Run Read.py, EDA.py and Model.py first, then:  streamlit run app.py

import json
import joblib
import pandas as pd
import streamlit as st

from Config import (CHART_DIR, LOG_FILE, METRICS_FILE, MODEL_FILE, OUT_DIR,
                    RISK_REPORT_FILE)
from features import CATEGORY_OPTIONS, add_engineered, apply_caps

st.set_page_config(page_title="Savings Churn Predictor", page_icon="🏦", layout="wide")


@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_FILE)


@st.cache_data
def load_csv(path):
    return pd.read_csv(path)


if not MODEL_FILE.exists():
    st.error("Model not found. Run `python Read.py` then `python Model.py` first.")
    st.stop()

bundle = load_bundle()
pipe, threshold, medium_t = bundle["pipeline"], bundle["threshold"], bundle["medium_threshold"]

st.title("🏦 Savings Account Churn Predictor")
st.caption(f"Model: {bundle['model_name']}  |  High-risk threshold: {threshold:.2f}")

tab_pred, tab_insights, tab_perf, tab_risk = st.tabs(
    ["🔮 Predict", "📊 Insights", "🤖 Model performance", "🚨 Risk report"])

# ------------------------------------------------------------------ Predict
with tab_pred:
    st.subheader("Enter customer details")
    c1, c2, c3 = st.columns(3)
    with c1:
        age = st.number_input("Age", 18, 100, 35)
        region = st.selectbox("Region", CATEGORY_OPTIONS["region"])
        employment = st.selectbox("Employment type", CATEGORY_OPTIONS["employment_type"])
        income = st.number_input("Annual income (INR)", 0, 5_000_000, 50_000, step=1000)
        tenure = st.number_input("Account tenure (months)", 1, 72, 24)
    with c2:
        plan = st.selectbox("App plan", CATEGORY_OPTIONS["app_plan"])
        risk_seg = st.selectbox("Risk segment", CATEGORY_OPTIONS["risk_segment"])
        txns = st.number_input("Monthly transactions", 0, 100, 7)
        spend = st.number_input("Monthly spend (INR)", 0, 500_000, 700, step=50)
        balance = st.number_input("Average balance (INR)", 0, 5_000_000, 7_000, step=500)
    with c3:
        failed = st.number_input("Failed payments (last 6 months)", 0, 20, 0)
        tickets = st.number_input("Support tickets (last 6 months)", 0, 30, 0)
        last_login = st.number_input("Days since last login", 0, 365, 7)
        goal = st.checkbox("Has a savings goal")
        auto = st.checkbox("Auto-save enabled")

    if st.button("Predict churn risk", type="primary"):
        row = pd.DataFrame([{
            "age": age, "region": region, "employment_type": employment,
            "annual_income_inr": income, "account_tenure_months": tenure,
            "app_plan": plan, "risk_segment": risk_seg, "monthly_transactions": txns,
            "monthly_spend_inr": spend, "average_balance_inr": balance,
            "failed_payments_6m": failed, "support_tickets_6m": tickets,
            "days_since_last_login": last_login, "has_savings_goal": int(goal),
            "auto_save_enabled": int(auto),
        }])
        row = add_engineered(apply_caps(row, bundle["caps"]))
        prob = float(pipe.predict_proba(row[bundle["features"]])[0, 1])

        if prob >= threshold:
            label, colour = "HIGH RISK", "🔴"
        elif prob >= medium_t:
            label, colour = "MEDIUM RISK", "🟠"
        else:
            label, colour = "LOW RISK", "🟢"

        m1, m2 = st.columns(2)
        m1.metric("Churn probability (next 90 days)", f"{prob:.1%}")
        m2.metric("Risk category", f"{colour} {label}")
        st.progress(min(prob, 1.0))

        st.markdown("**Suggested action**")
        if label == "HIGH RISK":
            st.write("Contact now with a personalised retention offer (e.g. a better "
                     "interest rate, fee waiver, or a prompt to enable auto-save).")
        elif label == "MEDIUM RISK":
            st.write("Include in an engagement campaign: in-app nudges, savings-goal "
                     "prompts, and a check on any failed payments.")
        else:
            st.write("No action needed. Keep standard communication.")

        reasons = []
        if failed >= 2: reasons.append("multiple failed payments")
        if last_login > 30: reasons.append("no login for over 30 days")
        if tenure <= 12: reasons.append("a new account (12 months or less)")
        if txns <= 2: reasons.append("very few monthly transactions")
        if tickets >= 2: reasons.append("repeated support tickets")
        if not auto: reasons.append("auto-save is switched off")
        if reasons:
            st.info("Factors in this profile linked to higher churn: " + ", ".join(reasons) + ".")

# ---------------------------------------------------------------- Insights
with tab_insights:
    st.subheader("Churn patterns in the data")
    log = json.loads(LOG_FILE.read_text()) if LOG_FILE.exists() else {}
    k1, k2, k3 = st.columns(3)
    k1.metric("Customers analysed", f"{log.get('rows_clean', 0):,}")
    k2.metric("Overall churn rate", f"{log.get('churn_rate', 0):.2%}")
    k3.metric("Invalid-age rows removed", f"{log.get('dropped_invalid_age', 0):,}")

    for title, name in [("Churn by failed payments", "failed_band"),
                        ("Churn by days since last login", "inactivity_band"),
                        ("Churn by account tenure", "tenure_band"),
                        ("Churn by risk segment", "risk_segment"),
                        ("Churn by auto-save", "auto_save_enabled")]:
        f = OUT_DIR / f"churn_by_{name}.csv"
        if f.exists():
            t = load_csv(f)
            st.markdown(f"**{title}**")
            st.bar_chart(t.set_index(t.columns[0])["churn_rate"])

    for img in ["02_churn_by_category.png", "05_churn_by_behaviour.png",
                "06_correlation_heatmap.png", "10_feature_importance.png"]:
        if (CHART_DIR / img).exists():
            st.image(str(CHART_DIR / img))

# ------------------------------------------------------ Model performance
with tab_perf:
    st.subheader("Model comparison (validation set)")
    if METRICS_FILE.exists():
        st.dataframe(load_csv(METRICS_FILE), width="stretch")
    st.subheader(f"Final test results: {bundle['model_name']} at threshold {threshold:.2f}")
    st.dataframe(pd.DataFrame([bundle["test_metrics"]]).round(4), width="stretch")
    for img in ["08_roc_pr_curves.png", "07_threshold_analysis.png", "09_confusion_matrix.png"]:
        if (CHART_DIR / img).exists():
            st.image(str(CHART_DIR / img))

# --------------------------------------------------------------- Risk report
with tab_risk:
    st.subheader("Customer risk report")
    if RISK_REPORT_FILE.exists():
        rep = load_csv(RISK_REPORT_FILE)
        sel = st.multiselect("Risk category", ["High", "Medium", "Low"], default=["High"])
        sub = rep[rep["risk_category"].isin(sel)]
        st.write(f"{len(sub):,} customers shown")
        st.dataframe(sub.head(1000), width="stretch")
        st.download_button("Download full risk report (CSV)",
                           rep.to_csv(index=False).encode("utf-8"),
                           "customer_risk_report.csv", "text/csv")
    else:
        st.info("Run Model.py to generate the risk report.")
