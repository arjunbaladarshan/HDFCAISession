"""
Train a small PyTorch MLP on behavioral_fraud_sample_data.csv (binary fraud classification).
Uses only stdlib csv + NumPy (no pandas/sklearn) for portability.

Debug logging: enabled by default (lines prefixed with [train-debug]).
  Set BEHAVIORAL_FRAUD_DEBUG=0 or pass --quiet to turn it off.

Outputs:
  - behavioral_fraud_pytorch_model.pt
  - behavioral_fraud_pytorch_meta.json
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

FEATURE_COLS = [
    "typing_interval_ms",
    "swipe_speed_px_s",
    "hold_angle_deg",
    "touch_pressure",
    "txn_hour",
    "amount",
    "behavior_drift_score",
]
TARGET_COL = "is_fraud"
RANDOM_STATE = 42


def _debug_enabled() -> bool:
    v = os.environ.get("BEHAVIORAL_FRAUD_DEBUG", "1").strip().lower()
    return v in ("1", "true", "yes", "on")


def dbg(msg: str) -> None:
    if _debug_enabled():
        print(f"[train-debug] {msg}", flush=True)


def load_xy(csv_path: Path) -> tuple[np.ndarray, np.ndarray]:
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            x = [float(row[c]) for c in FEATURE_COLS]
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


def fit_standardize(X_train: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = X_train.mean(axis=0, dtype=np.float64)
    std = X_train.std(axis=0, dtype=np.float64)
    std = np.where(std < 1e-8, 1.0, std)
    Xn = ((X_train - mean) / std).astype(np.float32)
    return Xn, mean.astype(np.float32), std.astype(np.float32)


def apply_standardize(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((X - mean) / std).astype(np.float32)


class FraudMLP(nn.Module):
    def __init__(self, n_features: int = 7, hidden1: int = 32, hidden2: int = 16):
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


def _count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _split_stats(name: str, y_arr: np.ndarray) -> None:
    n = len(y_arr)
    fraud = int(y_arr.sum())
    dbg(f"{name}: n={n} fraud={fraud} ({100.0 * fraud / max(n, 1):.2f}%) benign={n - fraud}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Train PyTorch fraud MLP.")
    ap.add_argument(
        "--quiet",
        action="store_true",
        help="Disable [train-debug] logs (same as BEHAVIORAL_FRAUD_DEBUG=0).",
    )
    ap.add_argument(
        "--epoch-delay",
        type=float,
        default=0.5,
        metavar="SEC",
        help="Sleep this many seconds after each epoch (e.g. 0.5 for demos). Default 0.5.",
    )
    args = ap.parse_args()
    if args.quiet:
        os.environ["BEHAVIORAL_FRAUD_DEBUG"] = "0"

    root = Path(__file__).resolve().parent
    csv_path = root / "behavioral_fraud_sample_data.csv"
    out_weights = root / "behavioral_fraud_pytorch_model.pt"
    out_meta = root / "behavioral_fraud_pytorch_meta.json"

    dbg(f"python={sys.version.split()[0]} torch={torch.__version__} cuda_available={torch.cuda.is_available()}")
    dbg(f"BEHAVIORAL_FRAUD_DEBUG={os.environ.get('BEHAVIORAL_FRAUD_DEBUG', '1')} (set to 0 to reduce logging)")
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    torch.manual_seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)

    X, y = load_xy(csv_path)
    dbg(f"loaded CSV X.shape={X.shape} y.shape={y.shape} dtype X={X.dtype}")
    if not np.isfinite(X).all():
        raise ValueError("X contains NaN or Inf — check CSV.")
    if not np.isfinite(y).all():
        raise ValueError("y contains NaN or Inf — check CSV.")
    _split_stats("full", y)

    X_train, X_test, y_train, y_test = stratified_train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    _split_stats("outer_train", y_train)
    _split_stats("outer_test", y_test)

    X_tr, X_val, y_tr, y_val = stratified_train_test_split(
        X_train, y_train, test_size=0.15, random_state=RANDOM_STATE + 1
    )
    _split_stats("inner_train (fit scaler + optimize)", y_tr)
    _split_stats("inner_val", y_val)

    X_tr, mean, std = fit_standardize(X_tr)
    X_val = apply_standardize(X_val, mean, std)
    X_test = apply_standardize(X_test, mean, std)
    dbg(f"scaler mean (first 3 features)={mean[:3].tolist()} std[:3]={std[:3].tolist()}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dbg(f"device={device}")
    model = FraudMLP(n_features=len(FEATURE_COLS)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    dbg(f"model params={_count_params(model)} architecture 7->32->16->1 (logits)")

    pos = float(y_tr.sum())
    neg = float(len(y_tr) - pos)
    pos_weight = torch.tensor([neg / max(pos, 1.0)], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    dbg(f"BCEWithLogitsLoss pos_weight={pos_weight.item():.4f} (neg/pos)")

    X_train_t = torch.from_numpy(X_tr).to(device)
    y_train_t = torch.from_numpy(y_tr).to(device)
    X_val_t = torch.from_numpy(X_val).to(device)
    y_val_t = torch.from_numpy(y_val).to(device)

    best_val = float("inf")
    best_state = None
    best_epoch = -1
    epochs = 600
    batch_size = 256
    n = len(X_train_t)
    dbg(f"epochs={epochs} batch_size={batch_size} inner_train_batches={(n + batch_size - 1) // batch_size}")

    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        epoch_loss = 0.0
        steps = 0
        first_batch_logged = False
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            xb = X_train_t[idx]
            yb = y_train_t[idx]
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()

            if _debug_enabled() and epoch == 0 and not first_batch_logged:
                with torch.no_grad():
                    gn = torch.sqrt(
                        sum((p.grad.detach() ** 2).sum() for p in model.parameters() if p.grad is not None)
                    ).item()
                dbg(
                    f"epoch 0 first batch: xb.shape={tuple(xb.shape)} yb.sum()={yb.sum().item():.0f} "
                    f"loss={loss.item():.6f} logits min/mean/max={logits.min().item():.3f}/"
                    f"{logits.mean().item():.3f}/{logits.max().item():.3f} grad_norm={gn:.6f}"
                )
                first_batch_logged = True

            optimizer.step()
            epoch_loss += loss.item()
            steps += 1

        model.eval()
        with torch.no_grad():
            v_logits = model(X_val_t)
            v_loss = criterion(v_logits, y_val_t).item()
            v_probs = torch.sigmoid(v_logits)
            v_pred = (v_probs >= 0.5).float()
            v_acc = (v_pred == y_val_t).float().mean().item()
        improved = v_loss < best_val
        if improved:
            best_val = v_loss
            best_epoch = epoch + 1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if _debug_enabled():
            dbg(
                f"epoch {epoch + 1:02d}/{epochs} train_loss={epoch_loss / max(steps, 1):.6f} "
                f"val_loss={v_loss:.6f} val_acc@0.5={v_acc:.4f} "
                f"{'*best*' if improved else ''}"
            )
        elif (epoch + 1) % 10 == 0:
            print(
                f"epoch {epoch + 1}/{epochs} train_loss={epoch_loss / max(steps, 1):.4f} val_loss={v_loss:.4f}",
                flush=True,
            )

        if args.epoch_delay > 0:
            time.sleep(args.epoch_delay)

    if best_state is not None:
        model.load_state_dict(best_state)
    dbg(f"restored best checkpoint from epoch {best_epoch} val_loss={best_val:.6f}")

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "feature_cols": FEATURE_COLS,
            "n_features": len(FEATURE_COLS),
        },
        out_weights,
    )

    meta = {
        "feature_cols": FEATURE_COLS,
        "target_col": TARGET_COL,
        "random_state": RANDOM_STATE,
        "test_size": 0.2,
        "scaler_mean": mean.tolist(),
        "scaler_scale": std.tolist(),
    }
    with open(out_meta, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(torch.from_numpy(X_test).to(device))).cpu().numpy()
    preds = (probs >= 0.5).astype(np.float32)
    acc = (preds == y_test).mean()
    dbg(
        f"test probs min/mean/max={probs.min():.4f}/{probs.mean():.4f}/{probs.max():.4f} "
        f"holdout acc@0.5={acc:.4f}"
    )
    print(f"\nSaved: {out_weights}")
    print(f"Saved: {out_meta}")
    print(f"Quick hold-out (internal test split) accuracy @0.5: {acc:.4f}")


if __name__ == "__main__":
    main()
