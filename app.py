"""Fraud detection API. Run: uvicorn app:app --reload
Then open http://127.0.0.1:8000/docs"""
import joblib
import pandas as pd
import xgboost as xgb
from fastapi import FastAPI
from pydantic import create_model

saved = joblib.load("model.joblib")
model, threshold, columns = saved["model"], saved["threshold"], saved["columns"]

# Builds the input form (V1..V28, Amount) from the training columns.
Transaction = create_model("Transaction", **{c: (float, ...) for c in columns})
app = FastAPI(title="Fraud Detection API")


def top_reasons(row, n=3):
    """The features that pushed this score up the most (XGBoost SHAP values)."""
    if not isinstance(model, xgb.XGBClassifier):
        return []
    shap = model.get_booster().predict(xgb.DMatrix(row), pred_contribs=True)[0][:-1]
    ranked = sorted(zip(columns, shap), key=lambda c: c[1], reverse=True)
    return [{"feature": f, "impact": round(float(v), 3)} for f, v in ranked[:n] if v > 0]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(tx: Transaction):
    row = pd.DataFrame([tx.model_dump()])[columns]
    score = float(model.predict_proba(row)[0, 1])
    return {"fraud_score": round(score, 4), "is_fraud": score >= threshold,
            "top_reasons": top_reasons(row)}
