"""Cost-optimal threshold tests."""

from __future__ import annotations

import numpy as np

from checkout_fraud_detection import optimize_threshold


def _synthetic_scores(seed=0, n=5000, fraud_rate=0.02):
    rng = np.random.default_rng(seed)
    y = (rng.uniform(size=n) < fraud_rate).astype(int)
    # Fraud scores are shifted higher than legit, but with overlap.
    scores = rng.beta(2, 8, size=n)
    scores = np.where(y == 1, np.clip(scores + 0.6, 0, 1), scores)
    return y, scores


def test_high_false_decline_cost_raises_threshold():
    """When FP is much more expensive than FN, the optimum shifts up."""
    y, s = _synthetic_scores(seed=1)
    low_ratio = optimize_threshold(y, s, cost_false_decline=1, cost_chargeback=100)
    high_ratio = optimize_threshold(y, s, cost_false_decline=100, cost_chargeback=1)
    assert high_ratio.best_threshold > low_ratio.best_threshold


def test_optimum_beats_default_half():
    y, s = _synthetic_scores(seed=2)
    res = optimize_threshold(
        y, s, cost_false_decline=200, cost_chargeback=50,
    )
    assert res.best_cost <= res.baseline_cost


def test_threshold_within_unit_interval():
    y, s = _synthetic_scores(seed=3)
    res = optimize_threshold(
        y, s, cost_false_decline=1, cost_chargeback=1,
    )
    assert 0.0 < res.best_threshold < 1.0
