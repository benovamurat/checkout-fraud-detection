"""Cost-based threshold optimizer.

Following Bahnsen et al. (2016), the optimal decision threshold for a
fraud model is the one that minimizes total expected cost, not the
one that maximizes statistical accuracy. Two costs dominate:

- ``cost_false_decline``: revenue and lifetime value lost when a
  legitimate transaction is declined.
- ``cost_chargeback``: chargeback fee plus stolen goods when a
  fraudulent transaction slips through.

The article argues that the ratio of these costs for typical
e-commerce merchants is somewhere between 3:1 and 8:1 in favor of the
false decline (false declines hurt more). The optimizer simply sweeps
candidate thresholds and picks the one with the lowest total cost on
the validation set.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass
class ThresholdResult:
    best_threshold: float
    best_cost: float
    baseline_cost: float
    grid: np.ndarray
    costs: np.ndarray
    false_declines: np.ndarray
    chargebacks: np.ndarray

    def summary(self) -> dict:
        """Flat dict, convenient for logging."""
        return {
            "best_threshold": float(self.best_threshold),
            "best_cost": float(self.best_cost),
            "baseline_cost": float(self.baseline_cost),
            "savings": float(self.baseline_cost - self.best_cost),
        }


def optimize_threshold(
    y_true: Iterable[int],
    y_score: Iterable[float],
    cost_false_decline: float,
    cost_chargeback: float,
    grid: Iterable[float] | None = None,
    baseline_threshold: float = 0.5,
) -> ThresholdResult:
    """Grid-search the threshold that minimizes expected cost.

    Parameters
    ----------
    y_true :
        Binary labels (1 = fraud).
    y_score :
        Predicted fraud probability in [0, 1].
    cost_false_decline :
        Dollar cost of declining a legitimate transaction (FP).
    cost_chargeback :
        Dollar cost of approving a fraudulent transaction (FN).
    grid :
        Candidate thresholds. Defaults to 501 points between 0.01 and
        0.99 which is dense enough for most cost ratios.
    baseline_threshold :
        A reference threshold for comparison (typically 0.5).

    Returns
    -------
    ThresholdResult
    """
    y_true = np.asarray(list(y_true), dtype=int)
    y_score = np.asarray(list(y_score), dtype=float)
    if grid is None:
        grid = np.linspace(0.01, 0.99, 501)
    grid = np.asarray(list(grid), dtype=float)

    costs = np.empty_like(grid)
    false_declines = np.empty_like(grid)
    chargebacks = np.empty_like(grid)
    for i, thr in enumerate(grid):
        pred = (y_score >= thr).astype(int)
        fp = int(((pred == 1) & (y_true == 0)).sum())
        fn = int(((pred == 0) & (y_true == 1)).sum())
        costs[i] = fp * cost_false_decline + fn * cost_chargeback
        false_declines[i] = fp
        chargebacks[i] = fn

    best_idx = int(np.argmin(costs))

    # Baseline cost at the reference threshold.
    pred_base = (y_score >= baseline_threshold).astype(int)
    fp_base = int(((pred_base == 1) & (y_true == 0)).sum())
    fn_base = int(((pred_base == 0) & (y_true == 1)).sum())
    baseline_cost = fp_base * cost_false_decline + fn_base * cost_chargeback

    return ThresholdResult(
        best_threshold=float(grid[best_idx]),
        best_cost=float(costs[best_idx]),
        baseline_cost=float(baseline_cost),
        grid=grid,
        costs=costs,
        false_declines=false_declines,
        chargebacks=chargebacks,
    )
