"""Feature engineering for checkout fraud detection.

The features are grouped into four families that match the hierarchy
described in the accompanying article: transaction features, velocity
features, device similarity, and mismatch flags. Each function is pure
and takes an explicit ``user_history`` frame so that the call is
point-in-time correct: the history passed in must contain only events
that occurred strictly before the transaction being scored.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Iterable

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Velocity features
# ---------------------------------------------------------------------------
def velocity_features(
    tx: pd.Series,
    user_history: pd.DataFrame,
    windows: Iterable[timedelta] = (
        timedelta(hours=1),
        timedelta(hours=24),
        timedelta(days=7),
    ),
) -> dict[str, float]:
    """Count-and-amount aggregations for the user across rolling windows.

    ``user_history`` must only contain transactions strictly before
    ``tx['timestamp']``. The amount z-score uses the 24h window's
    mean and standard deviation (with a small floor to avoid division
    by zero) which keeps the value finite even for first-time users.
    """
    now = pd.Timestamp(tx["timestamp"])
    amount = float(tx["amount"])
    feats: dict[str, float] = {}

    for w in windows:
        cutoff = now - w
        window_hist = user_history[user_history["timestamp"] > cutoff]
        key = _window_key(w)
        feats[f"txn_count_{key}"] = float(len(window_hist))
        feats[f"txn_amount_sum_{key}"] = float(window_hist["amount"].sum())
        feats[f"txn_amount_mean_{key}"] = (
            float(window_hist["amount"].mean()) if len(window_hist) else 0.0
        )
        feats[f"distinct_devices_{key}"] = float(window_hist["device_id"].nunique())
        feats[f"distinct_ips_{key}"] = float(window_hist["ip"].nunique())

    # Z-score versus the 24h window, a proxy for "is this amount
    # wildly outside the user's recent behavior".
    day_hist = user_history[
        user_history["timestamp"] > now - timedelta(hours=24)
    ]
    if len(day_hist) >= 3:
        mu = float(day_hist["amount"].mean())
        sigma = float(day_hist["amount"].std(ddof=0))
        feats["amount_zscore_24h"] = (amount - mu) / max(sigma, 1e-6)
    else:
        feats["amount_zscore_24h"] = 0.0

    # The acceleration ratio: activity in the last hour relative to the
    # trailing 24h average. Spikes correlate with stolen-card bursts.
    count_1h = feats["txn_count_1h"]
    count_24h = feats["txn_count_24h"]
    feats["velocity_accel_1h_vs_24h"] = (
        count_1h / (count_24h / 24.0) if count_24h >= 1 else 0.0
    )
    return feats


def _window_key(delta: timedelta) -> str:
    """Stable suffix for a rolling-window feature.

    We prefer hours for sub-day windows (so that 24h reads as "24h"
    rather than "1d") and days above that. The `features` module and
    the feature store use the same rule so their outputs interoperate.
    """
    seconds = int(delta.total_seconds())
    days = seconds // 86400
    hours = seconds // 3600
    if days >= 2 and seconds % 86400 == 0:
        return f"{days}d"
    if seconds % 3600 == 0:
        return f"{hours}h"
    return f"{seconds}s"


# ---------------------------------------------------------------------------
# Device similarity
# ---------------------------------------------------------------------------
def device_similarity(
    tx: pd.Series, user_history: pd.DataFrame
) -> dict[str, float]:
    """How much does this transaction's device/IP overlap with history.

    Returns raw similarity ratios. A brand new device on a user with a
    long history is a stronger signal than a new device on a brand-new
    user, so the ratio is also weighted by the total history size.
    """
    if user_history.empty:
        return {
            "device_seen_before": 0.0,
            "ip_seen_before": 0.0,
            "device_share": 0.0,
            "ip_share": 0.0,
        }
    device_matches = (user_history["device_id"] == tx["device_id"]).sum()
    ip_matches = (user_history["ip"] == tx["ip"]).sum()
    return {
        "device_seen_before": float(device_matches > 0),
        "ip_seen_before": float(ip_matches > 0),
        "device_share": float(device_matches / len(user_history)),
        "ip_share": float(ip_matches / len(user_history)),
    }


# ---------------------------------------------------------------------------
# Mismatch flags
# ---------------------------------------------------------------------------
def mismatch_flags(tx: pd.Series) -> dict[str, float]:
    """Deterministic mismatch indicators between identity fields.

    Each flag is 0 or 1. The BIN-country mismatch is the strongest
    signal empirically: a card issued in DE being used with a US
    billing address is not definitive fraud, but it raises the base
    rate meaningfully.
    """
    return {
        "bin_country_mismatch": float(
            tx["bin_country"] != tx["billing_country"]
        ),
        "billing_shipping_mismatch": float(
            tx["billing_country"] != tx["shipping_country"]
        ),
        "new_account_flag": float(int(tx["account_age_days"]) < 7),
        "high_risk_category": float(
            tx["product_category"] in {"electronics", "gift_cards"}
        ),
    }


# ---------------------------------------------------------------------------
# build_features: the single entry point used by the training and
# inference paths. The function iterates row by row so that each
# transaction sees only events strictly before its own timestamp, which
# is the point-in-time correctness the article calls out as the single
# most common source of training-serving skew.
# ---------------------------------------------------------------------------
def build_features(
    tx_df: pd.DataFrame, user_history: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Build the model feature matrix for a batch of transactions.

    ``user_history`` is optional. When omitted, the function treats
    ``tx_df`` itself as the history source and is careful to only use
    rows that precede each target row (so the output is leakage-free
    for training).
    """
    if user_history is None:
        user_history = tx_df
    # Sort for safe windowed lookups.
    user_history = user_history.sort_values("timestamp").reset_index(drop=True)
    records = []

    # Group history by user_id once to keep per-row lookups cheap.
    history_by_user: dict[str, pd.DataFrame] = {
        uid: g for uid, g in user_history.groupby("user_id")
    }

    for _, tx in tx_df.iterrows():
        uid = tx["user_id"]
        ts = pd.Timestamp(tx["timestamp"])
        hist = history_by_user.get(uid)
        if hist is None:
            hist_before = user_history.iloc[0:0]  # empty frame w/ right columns
        else:
            hist_before = hist[hist["timestamp"] < ts]

        row = {
            "tx_id": tx["tx_id"],
            "amount": float(tx["amount"]),
            "account_age_days": float(tx["account_age_days"]),
            "is_3ds": float(bool(tx["is_3ds"])),
            "hour_of_day": ts.hour,
            "day_of_week": ts.dayofweek,
        }
        row.update(velocity_features(tx, hist_before))
        row.update(device_similarity(tx, hist_before))
        row.update(mismatch_flags(tx))
        records.append(row)

    return pd.DataFrame.from_records(records).set_index("tx_id")
