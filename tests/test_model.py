"""Model fit / predict / calibrate / save-load tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from checkout_fraud_detection import (
    FraudDetector,
    build_features,
    generate_transactions,
    pr_auc,
)


def _small_split(seed=5):
    df = generate_transactions(n=10_000, fraud_rate=0.03, seed=seed)
    n = len(df)
    train = df.iloc[: int(0.70 * n)].reset_index(drop=True)
    val = df.iloc[int(0.70 * n): int(0.85 * n)].reset_index(drop=True)
    test = df.iloc[int(0.85 * n):].reset_index(drop=True)
    X_train = build_features(train)
    X_val = build_features(val, user_history=pd.concat([train, val]))
    X_test = build_features(test, user_history=pd.concat([train, val, test]))
    return (
        X_train,
        train["is_fraud"].to_numpy(),
        X_val,
        val["is_fraud"].to_numpy(),
        X_test,
        test["is_fraud"].to_numpy(),
    )


def test_fit_predict_reaches_minimum_pr_auc():
    X_train, y_train, X_val, y_val, X_test, y_test = _small_split(seed=5)
    det = FraudDetector(imbalance="class_weight", random_state=5)
    det.fit(X_train, y_train)
    det.calibrate(X_val, y_val)
    probs = det.predict_proba(X_test)
    assert probs.shape == (len(X_test),)
    assert float(probs.min()) >= 0.0
    assert float(probs.max()) <= 1.0
    assert pr_auc(y_test, probs) > 0.7


def test_save_load_round_trip(tmp_path: Path):
    X_train, y_train, X_val, y_val, X_test, _ = _small_split(seed=5)
    det = FraudDetector(imbalance="class_weight", random_state=5)
    det.fit(X_train, y_train)
    det.calibrate(X_val, y_val)
    p1 = det.predict_proba(X_test)

    artifact = tmp_path / "fd.pkl"
    det.save(artifact)
    det2 = FraudDetector.load(artifact)
    p2 = det2.predict_proba(X_test)
    np.testing.assert_allclose(p1, p2, rtol=1e-12, atol=1e-12)
