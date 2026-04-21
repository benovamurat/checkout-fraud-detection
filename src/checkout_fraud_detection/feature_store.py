"""A small in-memory feature store for real-time scoring.

The production architecture described in the article relies on a
streaming pipeline (Kafka -> Flink -> Redis) that continuously
maintains windowed aggregations. This module is the minimum honest
simulation of that idea: a Python ``dict`` keyed by user that stores a
rolling list of recent transactions, pruned lazily on every ``update``
and ``get_features`` call.

The point is not to replace a real feature store. It is to demonstrate
the semantics -- point-in-time correctness, windowed aggregation,
low-latency lookup -- in a form you can read in one sitting.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Deque, Iterable, Mapping

import numpy as np


DEFAULT_WINDOWS: tuple[timedelta, ...] = (
    timedelta(hours=1),
    timedelta(hours=24),
    timedelta(days=7),
)


@dataclass
class _UserEvents:
    """Per-user event buffer.

    Using a deque keeps appends and left-pops O(1); the retention
    policy only needs to drop events older than the largest window, so
    we carry at most a week of events per user.
    """

    events: Deque[dict] = field(default_factory=deque)


class RollingFeatureStore:
    """In-memory rolling feature store keyed by user_id.

    Parameters
    ----------
    windows :
        Ordered collection of timedeltas. The first window should be
        the shortest; the last is used as the retention horizon.
    """

    def __init__(
        self,
        windows: Iterable[timedelta] = DEFAULT_WINDOWS,
    ) -> None:
        self.windows = tuple(sorted(windows))
        if not self.windows:
            raise ValueError("RollingFeatureStore requires at least one window")
        self._retention = self.windows[-1]
        self._users: dict[str, _UserEvents] = defaultdict(_UserEvents)

    # -- mutation --------------------------------------------------------
    def update(self, tx: Mapping) -> None:
        """Insert a transaction event into the store.

        ``tx`` must contain at least ``user_id``, ``timestamp``, and
        ``amount``; other fields are stored verbatim for downstream use.
        """
        user_id = tx["user_id"]
        ts = tx["timestamp"]
        if not isinstance(ts, datetime):
            raise TypeError("tx['timestamp'] must be a datetime instance")
        buf = self._users[user_id].events
        buf.append(dict(tx))
        self._prune(buf, ts)

    def _prune(self, buf: Deque[dict], now: datetime) -> None:
        cutoff = now - self._retention
        while buf and buf[0]["timestamp"] <= cutoff:
            buf.popleft()

    # -- read ------------------------------------------------------------
    def get_features(
        self, user_id: str, at_time: datetime
    ) -> dict[str, float]:
        """Return rolling aggregations for ``user_id`` as of ``at_time``.

        Only events strictly before ``at_time`` are included. This is
        the semantics required for point-in-time correct training.
        """
        feats: dict[str, float] = {}
        if user_id not in self._users:
            for w in self.windows:
                key = _window_key(w)
                feats[f"count_{key}"] = 0.0
                feats[f"sum_amount_{key}"] = 0.0
                feats[f"mean_amount_{key}"] = 0.0
                feats[f"distinct_devices_{key}"] = 0.0
            feats["last_amount_zscore"] = 0.0
            return feats

        events = list(self._users[user_id].events)
        events = [e for e in events if e["timestamp"] < at_time]

        for w in self.windows:
            cutoff = at_time - w
            win = [e for e in events if e["timestamp"] > cutoff]
            key = _window_key(w)
            feats[f"count_{key}"] = float(len(win))
            feats[f"sum_amount_{key}"] = float(
                sum(e.get("amount", 0.0) for e in win)
            )
            feats[f"mean_amount_{key}"] = (
                float(np.mean([e.get("amount", 0.0) for e in win]))
                if win
                else 0.0
            )
            feats[f"distinct_devices_{key}"] = float(
                len({e.get("device_id") for e in win if e.get("device_id") is not None})
            )

        # Trailing 24h z-score. Falls back to 0 for cold users.
        day_amounts = [
            e.get("amount", 0.0)
            for e in events
            if e["timestamp"] > at_time - timedelta(hours=24)
        ]
        if len(day_amounts) >= 3:
            mu = float(np.mean(day_amounts))
            sigma = float(np.std(day_amounts))
            feats["last_amount_zscore"] = (day_amounts[-1] - mu) / max(sigma, 1e-6)
        else:
            feats["last_amount_zscore"] = 0.0
        return feats

    # -- diagnostics -----------------------------------------------------
    def __len__(self) -> int:
        return sum(len(u.events) for u in self._users.values())

    def users(self) -> list[str]:
        return list(self._users.keys())


def _window_key(delta: timedelta) -> str:
    """Stable suffix. Same rule as checkout_fraud_detection.features."""
    seconds = int(delta.total_seconds())
    days = seconds // 86400
    hours = seconds // 3600
    if days >= 2 and seconds % 86400 == 0:
        return f"{days}d"
    if seconds % 3600 == 0:
        return f"{hours}h"
    return f"{seconds}s"
