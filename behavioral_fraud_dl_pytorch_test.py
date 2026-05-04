"""
Load PyTorch MLP + scaler metadata; evaluate on the same stratified test split as training.
Requires: behavioral_fraud_pytorch_model.pt and behavioral_fraud_pytorch_meta.json
Uses only stdlib csv + NumPy + PyTorch.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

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
    n_pos = y.sum()
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("ROC-AUC undefined when only one class is present in y_true.")
    sum_ranks_pos = ranks[y == 1].sum()
    auc = (sum_ranks_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    return float(auc)


class FraudMLP(nn.Module):
    def __init__(self, n_features: int, hidden1: int = 32, hidden2: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden1),
            nn.ReLU(),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Linear(hidden2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def main() -> None:
    root = Path(__file__).resolve().parent
    csv_path = root / "behavioral_fraud_sample_data.csv"
    weights_path = root / "behavioral_fraud_pytorch_model.pt"
    meta_path = root / "behavioral_fraud_pytorch_meta.json"

    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    feature_cols = meta["feature_cols"]

    ckpt = torch.load(weights_path, map_location="cpu")
    n_features = int(ckpt.get("n_features", len(feature_cols)))

    X, y = load_xy(csv_path, feature_cols)
    _, X_test, _, y_test = stratified_train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    mean = np.asarray(meta["scaler_mean"], dtype=np.float32)
    scale = np.asarray(meta["scaler_scale"], dtype=np.float32)
    X_test = (X_test - mean) / scale

    model = FraudMLP(n_features=n_features)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    with torch.no_grad():
        logits = model(torch.from_numpy(X_test))
        probs = torch.sigmoid(logits).numpy()

    pred = (probs >= 0.5).astype(np.int64)
    tp = int(((pred == 1) & (y_test == 1)).sum())
    fp = int(((pred == 1) & (y_test == 0)).sum())
    fn = int(((pred == 0) & (y_test == 1)).sum())
    tn = int(((pred == 0) & (y_test == 0)).sum())
    acc = (pred == y_test.astype(np.int64)).mean()
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)

    print("=== PyTorch model: test split evaluation ===")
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
