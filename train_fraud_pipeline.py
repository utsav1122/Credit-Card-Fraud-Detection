#!/usr/bin/env python3
"""
Credit card fraud detection with:
1) Supervised classification
2) Unsupervised anomaly detection updated over time
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import List

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


RANDOM_STATE = 42


@dataclass
class BatchMetric:
    batch_id: int
    n_rows: int
    fraud_rate: float
    roc_auc: float
    pr_auc: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train fraud models from a Kaggle CSV.")
    parser.add_argument(
        "--csv",
        type=str,
        default="data/creditcard.csv",
        help="Path to Kaggle dataset CSV (e.g., creditcard.csv).",
    )
    parser.add_argument(
        "--stream-batches",
        type=int,
        default=12,
        help="Number of time-ordered batches for online anomaly updates.",
    )
    parser.add_argument(
        "--recent-window",
        type=int,
        default=120_000,
        help="Number of most recent normal rows kept when updating anomaly model.",
    )
    return parser.parse_args()


def optimal_f1_threshold(y_true: np.ndarray, y_score: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    # precision/recall has one extra element vs thresholds.
    f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    best_idx = int(np.argmax(f1))
    return float(thresholds[best_idx])


def load_dataset(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"Class"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset missing required columns: {sorted(missing)}")

    # Standard Kaggle credit-card fraud dataset includes "Time", V1..V28, "Amount", "Class".
    if "Time" in df.columns:
        df = df.sort_values("Time").reset_index(drop=True)
    else:
        # Fallback ordering if no explicit time signal exists.
        df = df.reset_index(drop=True)

    return df


def build_supervised_model(X_train: np.ndarray, y_train: np.ndarray) -> RandomForestClassifier:
    clf = RandomForestClassifier(
        n_estimators=350,
        max_depth=14,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)
    return clf


def evaluate_supervised(
    model: RandomForestClassifier,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> None:
    proba = model.predict_proba(X_test)[:, 1]
    roc = roc_auc_score(y_test, proba)
    pr = average_precision_score(y_test, proba)
    threshold = optimal_f1_threshold(y_test, proba)
    pred = (proba >= threshold).astype(int)
    f1 = f1_score(y_test, pred)

    print("\n=== Supervised Fraud Classifier ===")
    print(f"ROC-AUC: {roc:.4f}")
    print(f"PR-AUC : {pr:.4f}")
    print(f"Best F1 threshold: {threshold:.4f}")
    print(f"F1 @ best threshold: {f1:.4f}")
    print("\nClassification report:")
    print(classification_report(y_test, pred, digits=4))


def fit_anomaly_model(X_normals: np.ndarray) -> IsolationForest:
    model = IsolationForest(
        n_estimators=300,
        contamination=0.002,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(X_normals)
    return model


def run_time_adaptive_anomaly_detection(
    X_stream: np.ndarray,
    y_stream: np.ndarray,
    n_batches: int,
    recent_window: int,
) -> List[BatchMetric]:
    if n_batches < 2:
        raise ValueError("--stream-batches must be >= 2")

    # Bootstrap with the first batch of normal transactions only.
    split_indices = np.array_split(np.arange(len(X_stream)), n_batches)
    initial_idx = split_indices[0]
    initial_normals = X_stream[initial_idx][y_stream[initial_idx] == 0]
    if len(initial_normals) < 100:
        raise ValueError("Not enough normal transactions in first batch to bootstrap anomaly model.")

    anomaly_model = fit_anomaly_model(initial_normals)
    normal_pool = initial_normals.copy()
    metrics: List[BatchMetric] = []

    for batch_id, idx in enumerate(split_indices[1:], start=1):
        X_b = X_stream[idx]
        y_b = y_stream[idx]
        # Lower decision_function => more anomalous. Invert for AUC conventions.
        anomaly_score = -anomaly_model.decision_function(X_b)
        unique = np.unique(y_b)
        if len(unique) < 2:
            batch_roc = float("nan")
            # If no positives in the batch, PR-AUC is defined here as 0.0 for reporting.
            batch_pr = 0.0
        else:
            batch_roc = float(roc_auc_score(y_b, anomaly_score))
            batch_pr = float(average_precision_score(y_b, anomaly_score))
        metrics.append(
            BatchMetric(
                batch_id=batch_id,
                n_rows=len(y_b),
                fraud_rate=float(np.mean(y_b)),
                roc_auc=batch_roc,
                pr_auc=batch_pr,
            )
        )

        # Simulate periodic refresh using known legitimate transactions from this batch.
        legit = X_b[y_b == 0]
        if len(legit) > 0:
            normal_pool = np.concatenate([normal_pool, legit], axis=0)
            if len(normal_pool) > recent_window:
                normal_pool = normal_pool[-recent_window:]
            anomaly_model = fit_anomaly_model(normal_pool)

    return metrics


def print_anomaly_metrics(metrics: List[BatchMetric]) -> None:
    print("\n=== Time-Adaptive Unsupervised Anomaly Model ===")
    for m in metrics:
        print(
            f"Batch {m.batch_id:02d} | rows={m.n_rows:6d} | fraud_rate={m.fraud_rate:.4f} "
            f"| ROC-AUC={m.roc_auc:.4f} | PR-AUC={m.pr_auc:.4f}"
        )

    roc_mean = float(np.nanmean([m.roc_auc for m in metrics]))
    pr_mean = float(np.mean([m.pr_auc for m in metrics]))
    print("\nAverage across stream batches:")
    print(f"ROC-AUC mean: {roc_mean:.4f}")
    print(f"PR-AUC  mean: {pr_mean:.4f}")


def main() -> None:
    args = parse_args()
    df = load_dataset(args.csv)

    feature_cols = [c for c in df.columns if c != "Class"]
    X = df[feature_cols].to_numpy(dtype=np.float64)
    y = df["Class"].to_numpy(dtype=np.int64)

    # Keep temporal order by splitting without shuffling.
    split = int(len(df) * 0.7)
    X_train_raw, X_test_raw = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_test = scaler.transform(X_test_raw)

    supervised_model = build_supervised_model(X_train, y_train)
    evaluate_supervised(supervised_model, X_test, y_test)

    anomaly_metrics = run_time_adaptive_anomaly_detection(
        X_stream=X_test,
        y_stream=y_test,
        n_batches=args.stream_batches,
        recent_window=args.recent_window,
    )
    print_anomaly_metrics(anomaly_metrics)


if __name__ == "__main__":
    main()
