"""Train and compare fraud models, then save the best one.
Run: python train.py   (needs creditcard.csv in this folder)"""
import json
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

REVIEW_COST = 5.0  # assumed cost (EUR) of a person checking one flagged payment


def money_lost(y_true, flagged, amount):
    """Missed fraud loses the full amount. Every flagged payment costs a review."""
    missed = amount[(y_true == 1) & ~flagged].sum()
    return float(missed + REVIEW_COST * flagged.sum())


path = sys.argv[1] if len(sys.argv) > 1 else "creditcard.csv"

# 1. Load data. Class = 1 means fraud. Time is only an offset, so drop it.
df = pd.read_csv(path).drop_duplicates()
X, y = df.drop(columns=["Class", "Time"]), df["Class"]

# 2. Split 60/20/20. stratify keeps the same fraud share in each part.
X_tmp, X_test, y_tmp, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(
    X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=42)

# 3. Two models. Both give extra weight to the rare fraud class.
ratio = (y_train == 0).sum() / (y_train == 1).sum()
models = {
    "logistic_regression": make_pipeline(
        StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)),
    "xgboost": XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.1,
                             scale_pos_weight=ratio, random_state=42),
}

# 4. Choose the model on validation data. PR-AUC suits rare classes.
scores = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    scores[name] = average_precision_score(y_val, model.predict_proba(X_val)[:, 1])
    print(f"{name}: validation PR-AUC = {scores[name]:.3f}")
best = max(scores, key=scores.get)
model = models[best]

# 5. Choose the cut-off that loses the least money on validation data.
val_prob = model.predict_proba(X_val)[:, 1]
cutoffs = np.unique(np.concatenate([np.linspace(0.01, 0.99, 99), [0.995, 0.999]]))
costs = [money_lost(y_val, val_prob >= c, X_val["Amount"]) for c in cutoffs]
threshold = float(cutoffs[int(np.argmin(costs))])

# 6. Final score on test data the model has never seen.
prob = model.predict_proba(X_test)[:, 1]
pred = prob >= threshold
metrics = {
    "model": best,
    "threshold": round(threshold, 4),
    "test_pr_auc": round(float(average_precision_score(y_test, prob)), 3),
    "test_precision": round(float(precision_score(y_test, pred, zero_division=0)), 3),
    "test_recall": round(float(recall_score(y_test, pred)), 3),
    "review_cost_eur": REVIEW_COST,
    "test_loss_without_model_eur": round(
        money_lost(y_test, np.zeros(len(y_test), dtype=bool), X_test["Amount"]), 2),
    "test_loss_with_model_eur": round(money_lost(y_test, pred, X_test["Amount"]), 2),
}
print(json.dumps(metrics, indent=2))

joblib.dump({"model": model, "threshold": threshold, "columns": list(X.columns)},
            "model.joblib")
with open("metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)
