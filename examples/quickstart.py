"""Quickstart: generate data, train a model, score a transaction, print latency.

Run:

    python examples/quickstart.py

Should complete in under a minute on a laptop.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from checkout_fraud_detection import (
    FraudDetector,
    build_features,
    generate_transactions,
    latency_benchmark,
    pr_auc,
    precision_at_k,
)
from checkout_fraud_detection.rules import default_rule_engine


def main() -> None:
    print("Generating 40k synthetic transactions...")
    t0 = time.perf_counter()
    df = generate_transactions(n=40_000, fraud_rate=0.02, seed=7)
    print(f"  generated in {time.perf_counter() - t0:0.2f}s, fraud rate = "
          f"{df['is_fraud'].mean():.3%}")

    # Time-based split: first 70% for training, next 15% val, last 15% test.
    n = len(df)
    train = df.iloc[: int(0.70 * n)].reset_index(drop=True)
    val = df.iloc[int(0.70 * n): int(0.85 * n)].reset_index(drop=True)
    test = df.iloc[int(0.85 * n):].reset_index(drop=True)
    print(f"  train={len(train)}  val={len(val)}  test={len(test)}")

    print("Building features (point-in-time correct)...")
    t0 = time.perf_counter()
    X_train = build_features(train)
    X_val = build_features(val, user_history=pd.concat([train, val]))
    X_test = build_features(test, user_history=pd.concat([train, val, test]))
    print(f"  features built in {time.perf_counter() - t0:0.2f}s; "
          f"n_features = {X_train.shape[1]}")

    y_train = train["is_fraud"].to_numpy()
    y_val = val["is_fraud"].to_numpy()
    y_test = test["is_fraud"].to_numpy()

    print("Fitting LightGBM (class-weighted)...")
    t0 = time.perf_counter()
    det = FraudDetector(imbalance="class_weight", random_state=7)
    det.fit(X_train, y_train)
    print(f"  fit in {time.perf_counter() - t0:0.2f}s")

    print("Calibrating probabilities (isotonic)...")
    det.calibrate(X_val, y_val)

    # Evaluation on held-out test set.
    probs = det.predict_proba(X_test)
    ap = pr_auc(y_test, probs)
    p100 = precision_at_k(y_test, probs, k=100)
    print(f"  PR-AUC = {ap:0.3f}")
    print(f"  precision@100 = {p100:0.3f}")

    # Rule engine demo.
    engine = default_rule_engine()
    rule_hits = 0
    for _, row in test.iterrows():
        if engine.evaluate(row.to_dict())["decision"] == "block":
            rule_hits += 1
    print(f"  rule-engine hard blocks on test: {rule_hits}")

    # Score a single incoming transaction end-to-end with latency.
    sample = X_test.iloc[[0]]
    score = float(det.predict_proba(sample)[0])
    print(f"Sample single-tx fraud score: {score:0.4f}")

    # Latency benchmark on single-row inference.
    print("Benchmarking per-transaction latency (n=500)...")
    report = latency_benchmark(det.predict_proba, X_test, n_iter=500)
    print(
        f"  p50={report.p50_ms:0.2f}ms  p95={report.p95_ms:0.2f}ms  "
        f"p99={report.p99_ms:0.2f}ms  max={report.max_ms:0.2f}ms"
    )

    out_dir = Path("artifacts")
    out_dir.mkdir(exist_ok=True)
    det.save(out_dir / "fraud_detector.pkl")
    print(f"Saved model to {out_dir / 'fraud_detector.pkl'}")


if __name__ == "__main__":
    main()
