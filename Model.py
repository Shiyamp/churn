# Steps 3-9: feature engineering, train/validation/test split, model comparison,
# evaluation, threshold optimisation, risk report and saving the model.
# Run Read.py first.

import json
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from Config import (CAMPAIGN_COST_INR, CHART_DIR, CLEAN_FILE, LOG_FILE, METRICS_FILE,
                    MODEL_FILE, OUT_DIR, RANDOM_STATE, RETENTION_SUCCESS,
                    RETENTION_VALUE_INR, RISK_REPORT_FILE, TARGET, TEST_SIZE, VAL_SIZE)
from features import ALL_FEATURES, CAT_FEATURES, NUM_FEATURES, add_engineered

pd.set_option("display.width", 200)

# ---------- 1. Load data and build features ----------
df = pd.read_csv(CLEAN_FILE)
df = add_engineered(df)
X, y = df[ALL_FEATURES], df[TARGET]
print(f"Rows: {len(df):,} | Features: {len(ALL_FEATURES)} | Churn rate: {y.mean():.2%}")

# ---------- 2. Split: train / validation / test (all stratified) ----------
X_trainval, X_test, y_trainval, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
X_train, X_val, y_train, y_val = train_test_split(
    X_trainval, y_trainval, test_size=VAL_SIZE, stratify=y_trainval,
    random_state=RANDOM_STATE)
for name, part in [("train", y_train), ("validation", y_val), ("test", y_test)]:
    print(f"{name:10s} rows={len(part):6,}  churn rate={part.mean():.2%}")


# ---------- 3. Models (class imbalance handled with class weights) ----------
def make_pipeline(model, scale):
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),
        ("num", StandardScaler() if scale else "passthrough", NUM_FEATURES),
    ])
    return Pipeline([("pre", pre), ("model", model)])


models = {
    "Logistic Regression": make_pipeline(
        LogisticRegression(max_iter=1000, class_weight="balanced"), scale=True),
    "Random Forest": make_pipeline(
        RandomForestClassifier(n_estimators=300, min_samples_leaf=20, n_jobs=-1,
                               class_weight="balanced_subsample",
                               random_state=RANDOM_STATE), scale=False),
    "Extra Trees": make_pipeline(
        ExtraTreesClassifier(n_estimators=300, min_samples_leaf=20, n_jobs=-1,
                             class_weight="balanced_subsample",
                             random_state=RANDOM_STATE), scale=False),
}


def metrics(y_true, proba, threshold=0.5):
    pred = (proba >= threshold).astype(int)
    return {
        "Accuracy": accuracy_score(y_true, pred),
        "Precision": precision_score(y_true, pred, zero_division=0),
        "Recall": recall_score(y_true, pred),
        "F1": f1_score(y_true, pred),
        "ROC-AUC": roc_auc_score(y_true, proba),
        "PR-AUC": average_precision_score(y_true, proba),
    }


# ---------- 4. Train and compare on the VALIDATION set ----------
print("\nTraining models...")
val_proba, rows = {}, []
for name, pipe in models.items():
    pipe.fit(X_train, y_train)
    val_proba[name] = pipe.predict_proba(X_val)[:, 1]
    rows.append({"Model": name, **metrics(y_val, val_proba[name])})
comparison = pd.DataFrame(rows).set_index("Model").round(4)
print("\nMODEL COMPARISON (validation set, threshold 0.5)")
print(comparison)
comparison.to_csv(METRICS_FILE)

best_name = comparison["PR-AUC"].idxmax()      # PR-AUC suits the minority churn class
best = models[best_name]
print(f"\nBest model by PR-AUC: {best_name}")

# ---------- 5. Threshold optimisation on the VALIDATION set ----------
# Net benefit = saved value from contacted churners - cost of all campaign contacts.
def net_benefit(y_true, proba, t):
    flagged = proba >= t
    tp = int(((y_true == 1) & flagged).sum())
    return tp * RETENTION_VALUE_INR * RETENTION_SUCCESS - int(flagged.sum()) * CAMPAIGN_COST_INR


thresholds = np.round(np.arange(0.05, 0.95, 0.01), 2)
bp = val_proba[best_name]
sweep = pd.DataFrame({
    "threshold": thresholds,
    "precision": [precision_score(y_val, bp >= t, zero_division=0) for t in thresholds],
    "recall": [recall_score(y_val, bp >= t) for t in thresholds],
    "f1": [f1_score(y_val, bp >= t) for t in thresholds],
    "customers_flagged": [int((bp >= t).sum()) for t in thresholds],
    "net_benefit_inr": [net_benefit(y_val.values, bp, t) for t in thresholds],
})
sweep.to_csv(OUT_DIR / "threshold_sweep.csv", index=False)
best_t = float(sweep.loc[sweep["net_benefit_inr"].idxmax(), "threshold"])
f1_t = float(sweep.loc[sweep["f1"].idxmax(), "threshold"])
print(f"\nThreshold maximising business net benefit: {best_t}  (best-F1 threshold: {f1_t})")
print(sweep[sweep["threshold"] == best_t].round(3).to_string(index=False))

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(sweep["threshold"], sweep["precision"], label="Precision")
ax.plot(sweep["threshold"], sweep["recall"], label="Recall")
ax.plot(sweep["threshold"], sweep["f1"], label="F1")
ax.axvline(best_t, color="red", ls="--", label=f"chosen = {best_t}")
ax.set_xlabel("Threshold"); ax.set_title(f"Threshold analysis ({best_name}, validation)")
ax.legend(); fig.tight_layout(); fig.savefig(CHART_DIR / "07_threshold_analysis.png", dpi=120)
plt.close(fig)

# ---------- 6. FINAL evaluation on the untouched TEST set ----------
test_proba = best.predict_proba(X_test)[:, 1]
final = metrics(y_test, test_proba, best_t)
cm = confusion_matrix(y_test, (test_proba >= best_t).astype(int))
print(f"\nFINAL TEST RESULTS ({best_name}, threshold {best_t})")
for k, v in final.items():
    print(f"  {k:10s} {v:.4f}")
print("  Confusion matrix [[TN FP] [FN TP]]:\n", cm)
pd.DataFrame([final]).round(4).to_csv(OUT_DIR / "final_test_metrics.csv", index=False)

# All three models on the test set for the report
test_rows = []
for name, pipe in models.items():
    p = pipe.predict_proba(X_test)[:, 1]
    test_rows.append({"Model": name, **metrics(y_test, p, 0.5)})
pd.DataFrame(test_rows).set_index("Model").round(4).to_csv(OUT_DIR / "test_comparison_all_models.csv")

# Charts: ROC and PR curves (test set), confusion matrix
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for name, pipe in models.items():
    p = pipe.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, p)
    pr, rc, _ = precision_recall_curve(y_test, p)
    axes[0].plot(fpr, tpr, label=f"{name} ({roc_auc_score(y_test, p):.3f})")
    axes[1].plot(rc, pr, label=f"{name} ({average_precision_score(y_test, p):.3f})")
axes[0].plot([0, 1], [0, 1], "k--", lw=0.8)
axes[0].set(title="ROC curve (test)", xlabel="False positive rate", ylabel="True positive rate")
axes[1].axhline(y_test.mean(), color="k", ls="--", lw=0.8)
axes[1].set(title="Precision-Recall curve (test)", xlabel="Recall", ylabel="Precision")
axes[0].legend(); axes[1].legend()
fig.tight_layout(); fig.savefig(CHART_DIR / "08_roc_pr_curves.png", dpi=120); plt.close(fig)

fig, ax = plt.subplots(figsize=(4.5, 4))
ax.imshow(cm, cmap="Blues")
for i in range(2):
    for j in range(2):
        ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center")
ax.set_xticks([0, 1]); ax.set_xticklabels(["Pred no", "Pred churn"])
ax.set_yticks([0, 1]); ax.set_yticklabels(["Actual no", "Actual churn"])
ax.set_title(f"Confusion matrix (threshold {best_t})")
fig.tight_layout(); fig.savefig(CHART_DIR / "09_confusion_matrix.png", dpi=120); plt.close(fig)

# ---------- 7. Feature importance ----------
names = best.named_steps["pre"].get_feature_names_out()
est = best.named_steps["model"]
imp = est.feature_importances_ if hasattr(est, "feature_importances_") else np.abs(est.coef_[0])
importance = (pd.Series(imp, index=[n.split("__", 1)[1] for n in names])
              .sort_values(ascending=False))
importance.to_csv(OUT_DIR / "feature_importance.csv", header=["importance"])
print("\nTop 10 features:\n", importance.head(10).round(4))
fig, ax = plt.subplots(figsize=(8, 6))
importance.head(15)[::-1].plot.barh(ax=ax, color="#3D5A80")
ax.set_title(f"Top 15 features ({best_name})")
fig.tight_layout(); fig.savefig(CHART_DIR / "10_feature_importance.png", dpi=120); plt.close(fig)

# ---------- 8. Customer risk report ----------
medium_t = round(best_t / 2, 2)
def risk_label(p):
    return np.where(p >= best_t, "High", np.where(p >= medium_t, "Medium", "Low"))

all_proba = best.predict_proba(X)[:, 1]
split = pd.Series("train", index=df.index)
split.loc[X_val.index] = "validation"
split.loc[X_test.index] = "test"
report = pd.DataFrame({
    "customer_id": df["customer_id"], "split": split,
    "churn_probability": all_proba.round(4),
    "risk_category": risk_label(all_proba),
    "predicted_churn": (all_proba >= best_t).astype(int),
    "actual_churn_90d": y,
}).sort_values("churn_probability", ascending=False)
report.to_csv(RISK_REPORT_FILE, index=False)
print("\nRisk category counts (test customers only):")
print(report[report["split"] == "test"]["risk_category"].value_counts())
print("Actual churn rate by risk category (test):")
print(report[report["split"] == "test"].groupby("risk_category")["actual_churn_90d"]
      .agg(customers="size", churn_rate="mean").round(4))

# ---------- 9. Save model bundle for the Streamlit app ----------
log = json.loads(LOG_FILE.read_text())
caps = {c: log[f"iqr_bounds_{c}"] for c in
        ["annual_income_inr", "monthly_spend_inr", "average_balance_inr", "days_since_last_login"]}
joblib.dump({
    "pipeline": best, "model_name": best_name, "threshold": best_t,
    "medium_threshold": medium_t, "caps": caps, "features": ALL_FEATURES,
    "test_metrics": final,
}, MODEL_FILE)
print(f"\nSaved model: {MODEL_FILE}\nSaved report: {RISK_REPORT_FILE}")
