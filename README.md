# Fraud Detection API

Scores card transactions for fraud, chooses its cut-off by money saved, and gives reasons for each score.

## What is different here
- **Cost-based cut-off:** a missed fraud costs its full amount and each flagged payment costs 5 EUR to review (my assumption). The cut-off with the lowest total cost wins.
- **Reasons:** `/predict` returns the three features that raised the score most (SHAP values).

## Results
Kaggle data without duplicates: 283,726 transactions, 473 fraud. XGBoost beat logistic regression on validation PR-AUC (0.887 vs 0.788).

| Unseen test set | Result |
|---|---|
| Precision | 98.6% |
| Recall | 74.7% |
| PR-AUC | 0.816 |
| Loss without model | 14,766 EUR |
| Loss with model | 4,172 EUR |

The model misses about 1 in 4 frauds. The test set has only 95 frauds, so scores can move with a different split.

## Run
1. Put `creditcard.csv` from https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud in this folder.
2. On Windows, double-click `run_windows.bat`. Or run `pip install -r requirements.txt`, `python train.py`, `uvicorn app:app`.
3. Open http://127.0.0.1:8000/docs

Docker, after training: `docker build -t fraud-api .` then `docker run -p 8000:8000 fraud-api`

Built with help from Claude (AI assistant).
