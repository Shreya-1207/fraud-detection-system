from pathlib import Path
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (average_precision_score, roc_auc_score,
                             precision_score, recall_score, f1_score,
                             confusion_matrix, precision_recall_curve)

BASE = Path(__file__).resolve().parent.parent
(BASE / "models").mkdir(exist_ok=True)
(BASE / "reports").mkdir(exist_ok=True)

df = pd.read_csv(BASE / "data" / "processed" / "features.csv")
df = df.sort_values("Time").reset_index(drop=True)

# time-based split
split = int(len(df) * 0.8)
train = df.iloc[:split].copy()
test = df.iloc[split:].copy()
print("Train:", train.shape, "| fraud:", train["Class"].sum())
print("Test: ", test.shape, "| fraud:", test["Class"].sum())

# features and scaling
feature_cols = [c for c in df.columns if c not in ["txn_id", "Time", "Class"]]
for d in (train, test):
    d["Amount"] = np.log1p(d["Amount"])
    d["avg_amount_last_100"] = np.log1p(d["avg_amount_last_100"])
    d["amount_ratio"] = np.log1p(d["amount_ratio"])

scale_cols = ["Amount", "avg_amount_last_100", "amount_ratio",
              "txns_last_60s", "hour_of_day"]
scaler = StandardScaler()
train[scale_cols] = scaler.fit_transform(train[scale_cols])
test[scale_cols] = scaler.transform(test[scale_cols])

X_train, y_train = train[feature_cols], train["Class"]
X_test, y_test = test[feature_cols], test["Class"]

# evaluation helper
results = {}

def evaluate(name, model, X, y):
    prob = model.predict_proba(X)[:, 1]
    pred = (prob >= 0.5).astype(int)
    results[name] = {
        "PR-AUC": average_precision_score(y, prob),
        "ROC-AUC": roc_auc_score(y, prob),
        "Precision": precision_score(y, pred, zero_division=0),
        "Recall": recall_score(y, pred),
        "F1": f1_score(y, pred),
    }
    print("\n", name)
    print(confusion_matrix(y, pred))  # [[TN FP],[FN TP]]
    print(pd.Series(results[name]).round(3))
    return prob

# models
lr = LogisticRegression(class_weight="balanced", max_iter=1000)
lr.fit(X_train, y_train)
p_lr = evaluate("Logistic Regression", lr, X_test, y_test)

rf = RandomForestClassifier(n_estimators=100, max_depth=12,
                            class_weight="balanced_subsample",
                            n_jobs=-1, random_state=42)
rf.fit(X_train, y_train)
p_rf = evaluate("Random Forest", rf, X_test, y_test)

ratio = (y_train == 0).sum() / (y_train == 1).sum()
xgb = XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05,
                    scale_pos_weight=ratio, eval_metric="aucpr",
                    n_jobs=-1, random_state=42)
xgb.fit(X_train, y_train)
p_xgb = evaluate("XGBoost", xgb, X_test, y_test)

# compare
print("\n", pd.DataFrame(results).T.round(3))
for name, p in [("Logistic Regression", p_lr), ("Random Forest", p_rf), ("XGBoost", p_xgb)]:
    prec, rec, _ = precision_recall_curve(y_test, p)
    plt.plot(rec, prec, label=name)
plt.xlabel("Recall"); plt.ylabel("Precision"); plt.legend()
plt.title("Precision-Recall curves")
plt.savefig(BASE / "reports" / "pr_curves.png", bbox_inches="tight")
plt.close()

# best threshold for XGBoost
prec, rec, thr = precision_recall_curve(y_test, p_xgb)
f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-9)
best = f1.argmax()
print("\nBest threshold:", round(thr[best], 3))
print("Precision:", round(prec[best], 3), "| Recall:", round(rec[best], 3),
      "| F1:", round(f1[best], 3))

# save everything
joblib.dump(xgb, BASE / "models" / "xgb.joblib")
joblib.dump(rf, BASE / "models" / "rf.joblib")
joblib.dump(lr, BASE / "models" / "lr.joblib")
joblib.dump(scaler, BASE / "models" / "scaler.joblib")
joblib.dump(feature_cols, BASE / "models" / "feature_cols.joblib")
joblib.dump(float(thr[best]), BASE / "models" / "xgb_threshold.joblib")
print("\nModels saved.")