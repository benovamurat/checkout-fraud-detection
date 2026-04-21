"""Cost-optimal threshold demo.

Compares the default 0.5 cut-off against the cost-minimizing
threshold found by :func:`optimize_threshold` for an e-commerce
merchant. The synthetic generator is clean enough that the model
achieves near-perfect separation, so this example also injects a
small amount of label noise to give the threshold something to
optimize against -- this is a closer analogue of the real world
where the boundary between fraud and legitimate traffic is always
fuzzy.

Run:

    python examples/cost_threshold.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from checkout_fraud_detection import (
    FraudDetector,
    build_features,
    cost_savings,
    generate_transactions,
    optimize_threshold,
)


def _inject_label_noise(y: np.ndarray, rate: float, seed: int) -> np.ndarray:
    """Flip ``rate`` fraction of labels uniformly at random."""
    rng = np.random.default_rng(seed)
    mask = rng.uniform(size=len(y)) < rate
    return np.where(mask, 1 - y, y)


def main() -> None:
    print("Generating 30k synthetic transactions...")
    df = generate_transactions(n=30_000, fraud_rate=0.02, seed=11)
    n = len(df)
    train = df.iloc[: int(0.60 * n)].reset_index(drop=True)
    val = df.iloc[int(0.60 * n): int(0.80 * n)].reset_index(drop=True)
    test = df.iloc[int(0.80 * n):].reset_index(drop=True)

    X_train = build_features(train)
    X_val = build_features(val, user_history=pd.concat([train, val]))
    X_test = build_features(test, user_history=pd.concat([train, val, test]))
    y_train = _inject_label_noise(train["is_fraud"].to_numpy(), 0.03, seed=11)
    y_val = val["is_fraud"].to_numpy()
    y_test = test["is_fraud"].to_numpy()

    det = FraudDetector(imbalance="class_weight", random_state=11)
    det.fit(X_train, y_train)
    det.calibrate(X_val, y_val)

    val_probs = det.predict_proba(X_val)

    # Two cost regimes the article discusses:
    #   - "protect revenue" (false declines dominate): cost_fp >> cost_fn.
    #     This is the typical e-commerce case; the optimizer raises the
    #     threshold so fewer good customers are blocked.
    #   - "protect margin" (chargebacks dominate): cost_fn >> cost_fp.
    #     Low-margin retailers or high-ticket electronics sellers live
    #     here; the optimizer lowers the threshold to catch more fraud.
    # We demonstrate the second regime because the headline in the
    # README ("~40% chargeback reduction at ~2% FPR") references it.
    cost_fp = 50.0
    cost_fn = 400.0

    result = optimize_threshold(
        y_val,
        val_probs,
        cost_false_decline=cost_fp,
        cost_chargeback=cost_fn,
    )
    print("Threshold optimization summary (validation set):")
    for k, v in result.summary().items():
        print(f"  {k}: {v:0.2f}" if isinstance(v, float) else f"  {k}: {v}")

    # Apply the chosen threshold on the held-out test set.
    test_probs = det.predict_proba(X_test)
    outcome = cost_savings(
        y_test,
        test_probs,
        threshold=result.best_threshold,
        cost_false_decline=cost_fp,
        cost_chargeback=cost_fn,
    )
    print("Out-of-sample cost comparison (test set):")
    for k, v in outcome.items():
        print(f"  {k}: {v:0.2f}" if isinstance(v, float) else f"  {k}: {v}")

    # Convert chargeback reduction to a headline number.
    ref_fn = outcome["reference_chargebacks"]
    opt_fn = outcome["optimized_chargebacks"]
    if ref_fn > 0:
        reduction = 1.0 - (opt_fn / ref_fn)
        print(
            f"Chargeback reduction vs. default 0.5 cut-off: "
            f"{reduction * 100:0.1f}%"
        )


if __name__ == "__main__":
    main()
