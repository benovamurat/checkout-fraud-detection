"""Unit tests for feature engineering."""

from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd

from checkout_fraud_detection.features import (
    build_features,
    device_similarity,
    mismatch_flags,
    velocity_features,
)


def _mktx(user_id, ts, amount, device_id="D1", ip="1.1.1.1", country="US"):
    return {
        "tx_id": f"T-{ts.isoformat()}",
        "user_id": user_id,
        "timestamp": ts,
        "amount": amount,
        "currency": "USD",
        "bin": "411111",
        "bin_country": country,
        "billing_country": country,
        "shipping_country": country,
        "device_id": device_id,
        "ip": ip,
        "product_category": "apparel",
        "account_age_days": 100,
        "is_3ds": False,
        "is_fraud": 0,
    }


def test_velocity_counts_respect_time_windows():
    base = datetime(2026, 1, 1, 12, 0, 0)
    history = pd.DataFrame(
        [
            _mktx("U1", base - timedelta(hours=0, minutes=10), 50.0),
            _mktx("U1", base - timedelta(hours=0, minutes=30), 75.0),
            _mktx("U1", base - timedelta(hours=5), 120.0),
            _mktx("U1", base - timedelta(days=3), 60.0),
        ]
    )
    tx = pd.Series(_mktx("U1", base, 80.0))
    feats = velocity_features(tx, history)
    assert feats["txn_count_1h"] == 2
    assert feats["txn_count_24h"] == 3
    assert feats["txn_count_7d"] == 4


def test_mismatch_flags_fire_on_country_difference():
    tx = pd.Series(
        _mktx("U1", datetime(2026, 1, 1), 100, country="US")
        | {"shipping_country": "NG", "bin_country": "DE"}
    )
    feats = mismatch_flags(tx)
    assert feats["bin_country_mismatch"] == 1.0
    assert feats["billing_shipping_mismatch"] == 1.0


def test_device_similarity_with_no_history_returns_zeros():
    tx = pd.Series(_mktx("U_new", datetime(2026, 1, 1), 50))
    feats = device_similarity(tx, pd.DataFrame(columns=["device_id", "ip"]))
    assert feats["device_seen_before"] == 0.0
    assert feats["ip_seen_before"] == 0.0


def test_build_features_is_point_in_time_correct():
    base = datetime(2026, 1, 1, 12, 0, 0)
    rows = [
        _mktx("U1", base - timedelta(hours=2), 40.0),
        _mktx("U1", base - timedelta(hours=1), 60.0),
        _mktx("U1", base, 80.0),
    ]
    df = pd.DataFrame(rows)
    X = build_features(df)
    # The final row should see exactly the two prior events.
    last = X.iloc[-1]
    assert last["txn_count_24h"] == 2.0
    # The first row should see no prior history (zero velocity).
    first = X.iloc[0]
    assert first["txn_count_1h"] == 0.0
