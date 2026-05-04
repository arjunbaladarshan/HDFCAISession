"""
Train a small TensorFlow/Keras MLP on behavioral_fraud_sample_data.csv (binary fraud classification).
Uses only stdlib csv + NumPy + TensorFlow (no pandas/sklearn).

Debug logging: lines prefixed with [train-debug] (splits, scaler, class weights, each epoch).
  Set BEHAVIORAL_FRAUD_DEBUG=0 to silence, or pass --quiet.

Outputs:
  - behavioral_fraud_tf_model.keras
  - behavioral_fraud_tf_meta.json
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
import tensorflow as tf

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


def _split_stats(name: str, y_arr: np.ndarray) -> None:
    n = len(y_arr)
    fraud = int(y_arr.sum())
    dbg(f"{name}: n={n} fraud={fraud} ({100.0 * fraud / max(n, 1):.2f}%) benign={n - fraud}")


def build_model(n_features: int) -> tf.keras.Model:
    inp = tf.keras.Input(shape=(n_features,), name="features")
    x = tf.keras.layers.Dense(32, activation="relu")(inp)
    x = tf.keras.layers.Dense(16, activation="relu")(x)
    out = tf.keras.layers.Dense(1, activation="sigmoid", name="fraud_prob")(x)
    return tf.keras.Model(inp, out)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train TensorFlow fraud MLP.")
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
        help="Sleep this many seconds after each epoch (e.g. 0.5 for demos). Default 0.",
    )
    args = ap.parse_args()
    if args.quiet:
        os.environ["BEHAVIORAL_FRAUD_DEBUG"] = "0"

    tf.keras.utils.set_random_seed(RANDOM_STATE)

    root = Path(__file__).resolve().parent
    csv_path = root / "behavioral_fraud_sample_data.csv"
    out_model = root / "behavioral_fraud_tf_model.keras"
    out_meta = root / "behavioral_fraud_tf_meta.json"

    dbg(f"python={sys.version.split()[0]} tf={tf.__version__}")
    dbg(f"BEHAVIORAL_FRAUD_DEBUG={os.environ.get('BEHAVIORAL_FRAUD_DEBUG', '1')} (set to 0 or use --quiet to reduce logging)")
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    X, y = load_xy(csv_path)
    dbg(f"loaded CSV X.shape={X.shape} y.shape={y.shape}")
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

    pos = float(y_tr.sum())
    neg = float(len(y_tr) - pos)
    class_weight = {0: 1.0, 1: float(neg / max(pos, 1.0))}
    dbg(f"class_weight={class_weight}")

    n_features = len(FEATURE_COLS)
    model = build_model(n_features)
    dbg(f"model params={model.count_params()} architecture 7->32->16->1 (sigmoid)")
    if _debug_enabled():
        model.summary(print_fn=lambda s: dbg(s.rstrip()))

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )

    es = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=8, restore_best_weights=True
    )

    epoch_dbg = tf.keras.callbacks.LambdaCallback(
        on_epoch_end=lambda epoch, logs: dbg(
            f"epoch {epoch + 1:02d} loss={logs.get('loss', float('nan')):.6f} "
            f"val_loss={logs.get('val_loss', float('nan')):.6f} "
            f"val_acc={logs.get('val_accuracy', float('nan')):.4f} "
            f"val_auc={logs.get('val_auc', float('nan')):.4f}"
        )
    )

    first_batch = {"done": False}

    def on_batch_end(_batch, logs):
        if _debug_enabled() and not first_batch["done"]:
            first_batch["done"] = True
            dbg(
                f"first train batch: loss={logs.get('loss', float('nan')):.6f} "
                f"acc={logs.get('accuracy', float('nan')):.4f}"
            )

    batch_dbg = tf.keras.callbacks.LambdaCallback(on_batch_end=on_batch_end)

    callbacks = [es]
    fit_verbose = 1
    if _debug_enabled():
        callbacks.extend([epoch_dbg, batch_dbg])
        fit_verbose = 0

    if args.epoch_delay > 0:
        delay_s = args.epoch_delay

        def _sleep_after_epoch(_epoch: int, _logs: dict) -> None:
            time.sleep(delay_s)

        callbacks.append(tf.keras.callbacks.LambdaCallback(on_epoch_end=_sleep_after_epoch))

    model.fit(
        X_tr,
        y_tr,
        validation_data=(X_val, y_val),
        epochs=80,
        batch_size=256,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=fit_verbose,
    )

    dbg("fit finished (early stopping may have shortened run); best weights restored by callback")

    model.save(out_model)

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

    probs = model.predict(X_test, verbose=0).reshape(-1)
    pred = (probs >= 0.5).astype(np.float32)
    acc = (pred == y_test).mean()
    dbg(
        f"test probs min/mean/max={probs.min():.4f}/{probs.mean():.4f}/{probs.max():.4f} "
        f"holdout acc@0.5={acc:.4f}"
    )
    print(f"\nSaved: {out_model}")
    print(f"Saved: {out_meta}")
    print(f"Quick hold-out (internal test split) accuracy @0.5: {acc:.4f}")


if __name__ == "__main__":
    main()
