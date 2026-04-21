"""Evaluation metrics and latency benchmarking for fraud models.

The metrics here are the ones the article actually argues for -- PR
AUC rather than ROC AUC because class imbalance makes ROC
optimistic, precision@k because fraud teams have a fixed review
capacity, and cost savings as the language the business speaks.

Latency benchmarking is a first-class deliverable because the entire
point of the checkout architecture is operating inside a sub-100ms
budget; measuring inference wall-clock on the synthetic data gives a
concrete, reproducible anchor.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score


def pr_auc(
    y_true: Iterable[int], y_score: Iterable[float]
) -> float:
    """Area under the precision-recall curve.

    PR-AUC is preferred over ROC-AUC under class imbalance because the
    positive class is what we actually care about scoring well.
    """
    y_true = np.asarray(list(y_true), dtype=int)
    y_score = np.asarray(list(y_score), dtype=float)
    return float(average_precision_score(y_true, y_score))


def precision_at_k(
    y_true: Iterable[int],
    y_score: Iterable[float],
    k: int,
) -> float:
    """Precision among the top-k highest-scoring transactions.

    Used to size manual review queues: if the team can review 100
    transactions per day, precision@100 answers "of those 100, how
    many were actually fraud".
    """
    y_true = np.asarray(list(y_true), dtype=int)
    y_score = np.asarray(list(y_score), dtype=float)
    if k <= 0 or len(y_true) == 0:
        return 0.0
    k = min(k, len(y_true))
    top_idx = np.argpartition(-y_score, k - 1)[:k]
    return float(y_true[top_idx].mean())


def cost_savings(
    y_true: Iterable[int],
    y_score: Iterable[float],
    threshold: float,
    cost_false_decline: float,
    cost_chargeback: float,
    reference_threshold: float = 0.5,
) -> dict[str, float]:
    """Compare total cost at ``threshold`` against ``reference_threshold``."""
    y_true = np.asarray(list(y_true), dtype=int)
    y_score = np.asarray(list(y_score), dtype=float)

    def _cost(thr: float) -> tuple[float, int, int]:
        pred = (y_score >= thr).astype(int)
        fp = int(((pred == 1) & (y_true == 0)).sum())
        fn = int(((pred == 0) & (y_true == 1)).sum())
        return fp * cost_false_decline + fn * cost_chargeback, fp, fn

    opt_cost, opt_fp, opt_fn = _cost(threshold)
    ref_cost, ref_fp, ref_fn = _cost(reference_threshold)
    return {
        "threshold": float(threshold),
        "reference_threshold": float(reference_threshold),
        "optimized_cost": float(opt_cost),
        "reference_cost": float(ref_cost),
        "savings": float(ref_cost - opt_cost),
        "optimized_false_declines": int(opt_fp),
        "optimized_chargebacks": int(opt_fn),
        "reference_false_declines": int(ref_fp),
        "reference_chargebacks": int(ref_fn),
    }


@dataclass
class LatencyReport:
    p50_ms: float
    p95_ms: float
    p99_ms: float
    mean_ms: float
    max_ms: float
    n: int

    def summary(self) -> dict:
        return {
            "p50_ms": self.p50_ms,
            "p95_ms": self.p95_ms,
            "p99_ms": self.p99_ms,
            "mean_ms": self.mean_ms,
            "max_ms": self.max_ms,
            "n": self.n,
        }


def latency_benchmark(
    score_fn: Callable[[pd.DataFrame], np.ndarray],
    X: pd.DataFrame,
    n_iter: int = 500,
    warmup: int = 20,
) -> LatencyReport:
    """Time single-row scoring latency.

    The function scores one row at a time because that is the mode
    the service layer cares about: a checkout request is not
    batched. We include a warm-up phase so JIT / first-touch caches
    don't skew the tail.
    """
    if len(X) == 0:
        raise ValueError("latency_benchmark requires at least one row")
    # Warmup
    for i in range(min(warmup, len(X))):
        score_fn(X.iloc[[i]])

    timings: list[float] = []
    for i in range(n_iter):
        row = X.iloc[[i % len(X)]]
        t0 = time.perf_counter()
        score_fn(row)
        t1 = time.perf_counter()
        timings.append((t1 - t0) * 1000.0)
    arr = np.asarray(timings)
    return LatencyReport(
        p50_ms=float(np.percentile(arr, 50)),
        p95_ms=float(np.percentile(arr, 95)),
        p99_ms=float(np.percentile(arr, 99)),
        mean_ms=float(arr.mean()),
        max_ms=float(arr.max()),
        n=len(arr),
    )
