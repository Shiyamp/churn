# Step 2: Exploratory data analysis
# Run Read.py first. Saves charts to outputs/charts and tables/insights to outputs/.

import matplotlib
matplotlib.use("Agg")                      # save charts to files, no pop-up windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from Config import CLEAN_FILE, OUT_DIR, CHART_DIR, EDA_SUMMARY_FILE, TARGET

df = pd.read_csv(CLEAN_FILE)
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)
summary = []

def say(text=""):
    print(text)
    summary.append(str(text))

def save(fig, name):
    fig.tight_layout()
    fig.savefig(CHART_DIR / f"{name}.png", dpi=120)
    plt.close(fig)

overall = df[TARGET].mean()

# ---------- 1. Overall churn rate ----------
counts = df[TARGET].value_counts().sort_index()
say(f"1. OVERALL CHURN RATE: {overall:.2%}  "
    f"(churned {counts.get(1, 0):,} of {len(df):,}; imbalance ratio "
    f"{counts.get(0, 0) / max(counts.get(1, 1), 1):.1f} : 1)")
fig, ax = plt.subplots(figsize=(5, 4))
ax.bar(["Not churned", "Churned"], [counts.get(0, 0), counts.get(1, 0)],
       color=["#4C9F70", "#D1495B"])
ax.set_title("Churn distribution (churn_90d)")
for i, v in enumerate([counts.get(0, 0), counts.get(1, 0)]):
    ax.text(i, v, f"{v:,}", ha="center", va="bottom")
save(fig, "01_churn_distribution")

# ---------- 2. Demographics and account characteristics ----------
say("\n2. CHURN RATE BY CATEGORY")
df["age_band"] = pd.cut(df["age"], [17, 25, 35, 45, 55, 100],
                        labels=["18-25", "26-35", "36-45", "46-55", "56+"])
df["tenure_band"] = pd.cut(df["account_tenure_months"], [0, 12, 24, 48, 72],
                           labels=["0-12", "13-24", "25-48", "49-72"])
df["income_band"] = pd.qcut(df["annual_income_inr_raw"], 5,
                            labels=["Q1 lowest", "Q2", "Q3", "Q4", "Q5 highest"])
cat_cols = ["region", "employment_type", "app_plan", "risk_segment", "age_band",
            "tenure_band", "income_band", "has_savings_goal", "auto_save_enabled"]
tables = {}
for col in cat_cols:
    t = (df.groupby(col, observed=True)[TARGET]
           .agg(customers="size", churn_rate="mean").round(4))
    tables[col] = t
    say(f"\n{col}\n{t}")
    t.to_csv(OUT_DIR / f"churn_by_{col}.csv")

fig, axes = plt.subplots(3, 3, figsize=(15, 11))
for ax, col in zip(axes.ravel(), cat_cols):
    t = tables[col]
    ax.bar(t.index.astype(str), t["churn_rate"] * 100, color="#3D5A80")
    ax.axhline(overall * 100, color="red", ls="--", lw=1, label="overall")
    ax.set_title(f"Churn rate (%) by {col}")
    ax.tick_params(axis="x", rotation=30)
axes[0, 0].legend()
save(fig, "02_churn_by_category")

# ---------- 3. Balances, transactions, engagement ----------
num_cols = ["age", "annual_income_inr_raw", "account_tenure_months",
            "monthly_transactions", "monthly_spend_inr_raw",
            "average_balance_inr_raw", "failed_payments_6m",
            "support_tickets_6m", "days_since_last_login_raw"]
say("\n3. DESCRIPTIVE STATISTICS (original, uncapped values)")
desc = df[num_cols].describe(percentiles=[.25, .5, .75, .95]).T.round(2)
say(desc)
desc.to_csv(OUT_DIR / "descriptive_stats.csv")

fig, axes = plt.subplots(3, 3, figsize=(15, 11))
for ax, col in zip(axes.ravel(), num_cols):
    data = df[col]
    upper = data.quantile(0.99)                       # clip view at p99 for readability
    ax.hist(data[data <= upper], bins=40, color="#3D5A80")
    ax.set_title(f"{col} (shown up to 99th pct)")
save(fig, "03_distributions")

# ---------- 4. Churned vs non-churned ----------
say("\n4. CHURNED vs NOT CHURNED (mean and median)")
cmp_ = df.groupby(TARGET)[num_cols].agg(["mean", "median"]).T.round(2)
say(cmp_)
cmp_.to_csv(OUT_DIR / "churned_vs_not.csv")

fig, axes = plt.subplots(2, 4, figsize=(16, 8))
box_cols = ["average_balance_inr_raw", "monthly_spend_inr_raw", "monthly_transactions",
            "days_since_last_login_raw", "failed_payments_6m", "support_tickets_6m",
            "account_tenure_months", "annual_income_inr_raw"]
for ax, col in zip(axes.ravel(), box_cols):
    ax.boxplot([df.loc[df[TARGET] == 0, col], df.loc[df[TARGET] == 1, col]],
               tick_labels=["No churn", "Churn"], showfliers=False)
    ax.set_title(col)
save(fig, "04_boxplots_churn_vs_not")

# churn rate by behaviour bands
df["inactivity_band"] = pd.cut(df["days_since_last_login_raw"], [-1, 7, 14, 30, 60, 10000],
                               labels=["0-7", "8-14", "15-30", "31-60", "60+"])
df["txn_band"] = pd.cut(df["monthly_transactions"], [-1, 2, 5, 8, 12, 100],
                        labels=["0-2", "3-5", "6-8", "9-12", "13+"])
df["balance_band"] = pd.qcut(df["average_balance_inr_raw"], 5,
                             labels=["Q1 lowest", "Q2", "Q3", "Q4", "Q5 highest"])
df["failed_band"] = df["failed_payments_6m"].clip(upper=3).astype(str).replace("3", "3+")
beh_cols = ["inactivity_band", "txn_band", "balance_band", "failed_band"]
say("\nCHURN RATE BY BEHAVIOUR BAND")
fig, axes = plt.subplots(1, 4, figsize=(18, 4))
for ax, col in zip(axes, beh_cols):
    t = (df.groupby(col, observed=True)[TARGET]
           .agg(customers="size", churn_rate="mean").round(4))
    say(f"\n{col}\n{t}")
    t.to_csv(OUT_DIR / f"churn_by_{col}.csv")
    ax.bar(t.index.astype(str), t["churn_rate"] * 100, color="#EE6C4D")
    ax.axhline(overall * 100, color="black", ls="--", lw=1)
    ax.set_title(f"Churn rate (%) by {col}")
save(fig, "05_churn_by_behaviour")

# ---------- 5. Correlation ----------
corr_cols = num_cols + ["has_savings_goal", "auto_save_enabled", TARGET]
corr = df[corr_cols].corr().round(2)
corr.to_csv(OUT_DIR / "correlation_matrix.csv")
say("\n5. CORRELATION WITH CHURN (sorted)")
target_corr = corr[TARGET].drop(TARGET).sort_values(key=abs, ascending=False)
say(target_corr)

fig, ax = plt.subplots(figsize=(10, 8))
im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr))); ax.set_xticklabels(corr.columns, rotation=60, ha="right")
ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.columns)
for i in range(len(corr)):
    for j in range(len(corr)):
        ax.text(j, i, f"{corr.iloc[i, j]:.1f}", ha="center", va="center", fontsize=7)
fig.colorbar(im)
ax.set_title("Correlation matrix")
save(fig, "06_correlation_heatmap")

# highly correlated predictor pairs (overlapping information)
pairs = [(a, b, corr.loc[a, b]) for i, a in enumerate(corr_cols) for b in corr_cols[i + 1:]
         if TARGET not in (a, b) and abs(corr.loc[a, b]) > 0.7]
say("\nPredictor pairs with |correlation| > 0.7: " + (str(pairs) if pairs else "none"))

# ---------- 6. Missing-value flags vs churn ----------
say("\n6. CHURN RATE WHEN A VALUE WAS ORIGINALLY MISSING")
for col in [c for c in df.columns if c.endswith("_missing")]:
    r = df.groupby(col)[TARGET].mean().round(4).to_dict()
    say(f"{col}: {r}")

EDA_SUMMARY_FILE.write_text("\n".join(summary), encoding="utf-8")
print(f"\nCharts saved in: {CHART_DIR}\nSummary saved in: {EDA_SUMMARY_FILE}")
