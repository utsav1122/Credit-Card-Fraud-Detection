# Credit Card Fraud Detection (Supervised + Unsupervised Adaptive)

This project trains:
- A **supervised classification** model for fraud detection.
- An **unsupervised anomaly** model that is **updated over time** using recent legitimate transactions.

## Kaggle Dataset

Use this Kaggle dataset:
- [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

After downloading from Kaggle, place the file here:

```bash
data/creditcard.csv
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python3 train_fraud_pipeline.py --csv data/creditcard.csv --stream-batches 12 --recent-window 120000
```

## What the script does

- Uses time-ordered split (first 70% train, last 30% test).
- Trains a supervised `RandomForestClassifier`.
- Reports `ROC-AUC`, `PR-AUC`, and best-threshold `F1`.
- Trains an unsupervised `IsolationForest` on normal transactions.
- Evaluates anomaly detection batch-by-batch on the time stream.
- Re-fits anomaly model after each batch using a rolling window of recent normal data.

This gives you both a strong labeled fraud classifier and an anomaly detector that adapts to evolving transaction behavior.
