"""Unit tests for the rolling feature store."""

from __future__ import annotations

from datetime import datetime, timedelta

from checkout_fraud_detection.feature_store import RollingFeatureStore


def _ev(user, ts, amount, device="D1"):
    return {"user_id": user, "timestamp": ts, "amount": amount, "device_id": device}


def test_empty_store_returns_zero_features():
    store = RollingFeatureStore()
    feats = store.get_features("U_missing", datetime(2026, 1, 1))
    assert feats["count_1h"] == 0
    assert feats["count_24h"] == 0
    assert feats["count_7d"] == 0
    assert feats["last_amount_zscore"] == 0


def test_rolling_aggregation_respects_windows():
    store = RollingFeatureStore()
    now = datetime(2026, 1, 1, 12, 0, 0)
    store.update(_ev("U1", now - timedelta(minutes=10), 50.0))
    store.update(_ev("U1", now - timedelta(minutes=30), 75.0))
    store.update(_ev("U1", now - timedelta(hours=5), 120.0))
    store.update(_ev("U1", now - timedelta(days=3), 60.0))

    feats = store.get_features("U1", now)
    assert feats["count_1h"] == 2
    assert feats["count_24h"] == 3
    assert feats["count_7d"] == 4
    assert feats["sum_amount_1h"] == 125.0


def test_point_in_time_query_ignores_future_events():
    store = RollingFeatureStore()
    now = datetime(2026, 1, 1, 12, 0, 0)
    store.update(_ev("U1", now - timedelta(minutes=10), 50.0))
    # Query 30 minutes before ``now`` -> the above event is in the future
    # relative to that query and must be excluded.
    feats = store.get_features("U1", now - timedelta(minutes=30))
    assert feats["count_1h"] == 0
    assert feats["sum_amount_1h"] == 0


def test_retention_prunes_events_outside_largest_window():
    store = RollingFeatureStore(
        windows=[timedelta(hours=1), timedelta(hours=24)]
    )
    t0 = datetime(2026, 1, 1, 12, 0, 0)
    store.update(_ev("U1", t0, 10.0))
    # Advance far enough that the original event falls out of retention.
    store.update(_ev("U1", t0 + timedelta(hours=48), 15.0))
    assert len(store) == 1
