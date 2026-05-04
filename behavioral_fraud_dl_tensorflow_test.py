"""
Load Keras model + scaler metadata; evaluate on the same stratified test split as training.
Requires: behavioral_fraud_tf_model.keras and behavioral_fraud_tf_meta.json
Uses only stdlib csv + NumPy + TensorFlow.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

TARGET_COL = "is_fraud"
RANDOM_STATE = 42


def load_xy(csv_path: Path, feature_cols: list[str]) -> tuple[np.ndarray, np.ndarray]:
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            x = [float(row[c]) for c in feature_cols]
            rows.append(x + [int(row[TARGET_COL])])
    arr = np.asarray(rows, dtype=np.float64)
    X = arr[:, :-1].astype(np.float32)
    y = arr[:, -1].astype(np.float32)
    return X, y


def stratified_train_test_split(
    X: np.ndarray, y: np.ndarray, test_size: float, random_state: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.RandomState(random_state)
    train_idx: list[int] = []
    test_idx: list[int] = []
    for label in (0.0, 1.0):
        idx = np.where(y == label)[0]
        rng.shuffle(idx)
        n = len(idx)
        n_test = int(np.round(n * test_size))
        n_test = max(0, min(n_test, n - 1)) if n > 1 else 0
        test_idx.extend(idx[:n_test].tolist())
        train_idx.extend(idx[n_test:].tolist())
    train_idx = np.asarray(train_idx, dtype=np.int64)
    test_idx = np.asarray(test_idx, dtype=np.int64)
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def roc_auc_binary(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = y_true.astype(np.int64)
    s = scores.astype(np.float64)
    order = np.argsort(s)
    ranks = np.empty_like(s, dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1, dtype=np.float64)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("ROC-AUC undefined when only one class is present in y_true.")
    sum_ranks_pos = ranks[y == 1].sum()
    auc = (sum_ranks_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    return float(auc)


def main() -> None:
    root = Path(__file__).resolve().parent
    csv_path = root / "behavioral_fraud_sample_data.csv"
    model_path = root / "behavioral_fraud_tf_model.keras"
    meta_path = root / "behavioral_fraud_tf_meta.json"

    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    feature_cols = meta["feature_cols"]

    model = tf.keras.models.load_model(model_path)

    X, y = load_xy(csv_path, feature_cols)
    _, X_test, _, y_test = stratified_train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    mean = np.asarray(meta["scaler_mean"], dtype=np.float32)
    scale = np.asarray(meta["scaler_scale"], dtype=np.float32)
    X_test = (X_test - mean) / scale

    probs = model.predict(X_test, verbose=0).reshape(-1)
    pred = (probs >= 0.5).astype(np.int64)
    y_int = y_test.astype(np.int64)

    tp = int(((pred == 1) & (y_int == 1)).sum())
    fp = int(((pred == 1) & (y_int == 0)).sum())
    fn = int(((pred == 0) & (y_int == 1)).sum())
    tn = int(((pred == 0) & (y_int == 0)).sum())
    acc = (pred == y_int).mean()
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)

    print("=== TensorFlow model: test split evaluation ===")
    print(f"Rows in test split: {len(y_test)}")
    print(f"Accuracy @0.5: {acc:.4f}")
    print(f"Precision (fraud): {prec:.4f}  Recall (fraud): {rec:.4f}")
    try:
        print(f"ROC-AUC: {roc_auc_binary(y_test, probs):.4f}")
    except ValueError as e:
        print(f"ROC-AUC: n/a ({e})")
    print(f"Confusion [tn fp; fn tp]: {tn} {fp} / {fn} {tp}")


if __name__ == "__main__":
    main()
