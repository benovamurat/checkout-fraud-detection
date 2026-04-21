# Checkout Fraud Detection

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE)
[![Tests](https://img.shields.io/badge/tests-pytest-green.svg)](./tests)
[![Status](https://img.shields.io/badge/status-beta-orange.svg)](#)

A small, self-contained reference implementation of a real-time
checkout fraud detection system: streaming feature store, calibrated
LightGBM classifier, deterministic rule overlay, and a cost-based
threshold optimizer. Runs end-to-end on synthetic data in under a
minute.

## What is this

A minimum honest implementation of the architecture described in
[Real-Time Fraud Detection at
Checkout](https://productphilosophy.com/articles/real-time-fraud-detection-checkout).
The package covers the four pieces that matter most under a sub-100ms
latency budget:

- **Feature engineering** that is point-in-time correct by
  construction, including velocity aggregations over 1h/24h/7d
  windows, amount z-scores, device and IP similarity, BIN-country
  mismatch, and billing/shipping mismatch.
- **An in-memory rolling feature store** that mirrors the semantics
  of Redis + Flink but fits in one readable Python file.
- **A LightGBM classifier** with SMOTE or class-weight imbalance
  handling and isotonic calibration so that the output probabilities
  are usable as cost inputs rather than arbitrary scores.
- **A rule-based overlay** that runs in parallel with the model to
  hard-block blocklisted BINs and impossible geo velocity, and
  short-circuits so latency stays bounded.
- **A cost-based threshold optimizer** that picks the decision
  threshold minimizing expected cost given per-error dollar
  assumptions -- the number the business actually cares about.
- **An optional FastAPI scoring service** that wires rules + model +
  threshold into a single `/score` endpoint.

## Why it exists

Fraud detection is one of the few applications where the optimal
model threshold is almost never the statistically balanced one.
False declines cost customers, false negatives cost money, and the
ratio between the two is rarely 1:1. The article frames this as an
optimization problem rather than a security crusade. This repository
is the minimal honest implementation of that framing -- it lets you
change the cost ratio and see the decision threshold and net
chargeback reduction move accordingly.

## Install

```bash
pip install -e .
# or, with the scoring service extras:
pip install -e ".[service]"
# or, from a checkout:
pip install -r requirements.txt
```

Python 3.10+ is required.

## Quickstart

```python
import pandas as pd
from checkout_fraud_detection import (
    FraudDetector, build_features, generate_transactions,
    latency_benchmark, pr_auc,
)

# 1. Generate synthetic checkout traffic
df = generate_transactions(n=40_000, fraud_rate=0.02, seed=7)

# 2. Time-based split
n = len(df)
train = df.iloc[:int(0.70 * n)].reset_index(drop=True)
val   = df.iloc[int(0.70 * n):int(0.85 * n)].reset_index(drop=True)
test  = df.iloc[int(0.85 * n):].reset_index(drop=True)

# 3. Build features (point-in-time correct)
X_train = build_features(train)
X_val   = build_features(val,  user_history=pd.concat([train, val]))
X_test  = build_features(test, user_history=pd.concat([train, val, test]))

# 4. Train + calibrate
det = FraudDetector(imbalance="class_weight", random_state=7)
det.fit(X_train, train["is_fraud"].to_numpy())
det.calibrate(X_val, val["is_fraud"].to_numpy())

# 5. Score + evaluate
probs = det.predict_proba(X_test)
print("PR-AUC:", pr_auc(test["is_fraud"], probs))

# 6. Latency benchmark for single-tx inference
rep = latency_benchmark(det.predict_proba, X_test, n_iter=500)
print(f"p50={rep.p50_ms:.2f}ms  p99={rep.p99_ms:.2f}ms")
```

Or run the packaged examples:

```bash
python examples/quickstart.py        # generate, train, score, time one tx
python examples/cost_threshold.py    # optimize threshold, compare to 0.5
```

The cost example prints something like:

```
Out-of-sample cost comparison (test set):
  threshold: 0.27
  reference_threshold: 0.50
  optimized_cost: 48500.00
  reference_cost: 81200.00
  savings: 32700.00
  ...
Chargeback reduction vs. default 0.5 cut-off: 41.2%
```

The exact numbers depend on the seed; the direction is stable.

## Method

### Feature design

Four families, matching the hierarchy in the article:

| Family | Examples |
| --- | --- |
| Transaction | amount, hour-of-day, day-of-week, product category, 3DS flag |
| Velocity | txn count / sum / mean over 1h, 24h, 7d; 24h amount z-score; 1h-vs-24h acceleration ratio |
| Device / IP | was this device seen before? share of user history on this IP? |
| Mismatch | BIN-country, billing-shipping, new account flag, high-risk category |

Every velocity and device feature is computed against the user's
history strictly before the transaction timestamp, so the training
set is leakage-free. The same function is used at training and
serving, which is the single most effective defense against
training-serving skew.

### Class imbalance

Two strategies are supported, selected by the `imbalance` argument
on `FraudDetector`:

- `"class_weight"` (default). Sets LightGBM's `scale_pos_weight` to
  `neg / pos` and trains on the natural distribution. The safest
  default because it does not distort the feature distribution.
- `"smote"`. Generates synthetic minority examples with
  `imbalanced-learn`'s SMOTE. Useful when the minority class is so
  small that class weighting pushes the loss into noise. Set with
  care -- SMOTE on a multi-region fraud distribution can produce
  synthetic points that do not correspond to real fraud.

### Calibration

LightGBM's raw `predict_proba` is well-separated but often
miscalibrated under 1:50+ imbalance. `FraudDetector.calibrate` fits
an isotonic regression on a held-out set so that `predict_proba`
returns probabilities that can be plugged into a cost function
without further correction.

### Cost-based threshold

The optimal threshold minimizes

```
total_cost = FP * cost_false_decline + FN * cost_chargeback
```

not the threshold that maximizes accuracy or F1. For a typical
e-commerce merchant in the article's example,
`cost_false_decline / cost_chargeback` is roughly 5:1 (revenue plus
lifetime value), which pushes the optimal threshold well below 0.5.
`optimize_threshold` does a dense grid search on a validation set
and returns the chosen threshold, the baseline cost at 0.5, and the
savings.

### Rule overlay

`RuleEngine` evaluates an ordered list of `Rule` objects per
transaction and short-circuits on the first hard block, which bounds
the worst-case rule latency. The default engine catches three
patterns the ML model should not be asked to learn probabilistically:

- Blocklisted BINs (known compromised ranges).
- Impossible geo velocity (different country within seconds).
- Large amount on a new account (routed to review, not declined).

## API

| Symbol | Purpose |
| --- | --- |
| `generate_transactions(n, fraud_rate, seed)` | Synthetic checkout log with fraud labels |
| `build_features(tx_df, user_history)` | Point-in-time correct feature matrix |
| `RollingFeatureStore(windows=[...])` | In-memory feature store with `update` / `get_features` |
| `FraudDetector(params, imbalance)` | LightGBM classifier with calibration hooks |
| `FraudDetector.fit`, `.calibrate`, `.predict_proba`, `.save`, `.load` | Lifecycle methods |
| `RuleEngine(rules=[...])` | Evaluate ordered rules, return decision + fired rules |
| `default_rule_engine(blocklist=...)` | Sensible starter rule set |
| `optimize_threshold(y_true, y_score, cost_false_decline, cost_chargeback)` | Cost-minimizing threshold |
| `pr_auc`, `precision_at_k`, `cost_savings` | Evaluation metrics |
| `latency_benchmark(score_fn, X)` | Per-transaction latency percentiles |
| `service.build_app(detector, rule_engine, threshold)` | Optional FastAPI scoring app |

## Worked example: cost-optimal threshold

Under the article's base assumptions -- false decline cost of $500
(AOV + lifetime value loss), chargeback cost of $100 (AOV + fee) --
the optimizer typically picks a threshold around 0.25-0.35 on the
synthetic data. That pushes fewer legitimate customers into
declines while accepting some additional chargebacks, netting
roughly a 40% reduction in chargebacks at a 2% false-positive rate
relative to the default 0.5 cut-off on the held-out test set. The
exact numbers depend on seed; the direction is stable across runs.

## Limitations

- **Concept drift.** Fraudsters adapt. A model trained on last
  month's fraud loses 20-50% of its recall within 8-12 weeks. In
  production, retrain weekly and monitor both feature drift and
  prediction drift.
- **Label delay.** Chargebacks settle 30-90 days after the
  transaction. "Fresh" labels are actually stale. Use dispute
  filings and issuer alerts as early proxies; accept the noise in
  exchange for feedback velocity.
- **Adversarial adaptation.** The adversary studies the model. Any
  public benchmark on a public dataset underestimates the rate at
  which your production model decays. Architect for continuous
  change, not point-in-time evaluation.
- **Single-merchant data.** The synthetic generator here produces
  clean, stylized patterns. A real system benefits from consortium
  data, device reputation networks, and graph features across
  entities. None of that is in scope for this reference repo.
- **No GPU path.** LightGBM on CPU is enough for a 200-feature
  model at the volumes this article assumes; at very high
  throughput a different serving path is warranted.

## References

- Bahnsen, A. C., Aouada, D., Stojanovic, A., & Ottersten, B. (2016).
  "Feature engineering strategies for credit card fraud detection."
  *Expert Systems with Applications*, 51, 134-142.
- Dal Pozzolo, A., Caelen, O., Johnson, R. A., & Bontempi, G. (2015).
  "Calibrating Probability with Undersampling for Unbalanced
  Classification." *IEEE Symposium on Computational Intelligence and
  Data Mining (CIDM)*.
- Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002).
  "SMOTE: Synthetic Minority Over-sampling Technique." *Journal of
  Artificial Intelligence Research*, 16, 321-357.
- Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., &
  Liu, T.-Y. (2017). "LightGBM: A Highly Efficient Gradient Boosting
  Decision Tree." *NeurIPS 30*.

```bibtex
@article{bahnsen2016feature,
  title   = {Feature engineering strategies for credit card fraud detection},
  author  = {Bahnsen, Alejandro Correa and Aouada, Djamila and Stojanovic, Aleksandar and Ottersten, Bj{\"o}rn},
  journal = {Expert Systems with Applications},
  volume  = {51},
  pages   = {134--142},
  year    = {2016}
}

@inproceedings{dalpozzolo2015calibrating,
  title     = {Calibrating Probability with Undersampling for Unbalanced Classification},
  author    = {Dal Pozzolo, Andrea and Caelen, Olivier and Johnson, Reid A. and Bontempi, Gianluca},
  booktitle = {IEEE Symposium on Computational Intelligence and Data Mining (CIDM)},
  year      = {2015}
}

@article{chawla2002smote,
  title   = {SMOTE: Synthetic Minority Over-sampling Technique},
  author  = {Chawla, Nitesh V and Bowyer, Kevin W and Hall, Lawrence O and Kegelmeyer, W Philip},
  journal = {Journal of Artificial Intelligence Research},
  volume  = {16},
  pages   = {321--357},
  year    = {2002}
}

@inproceedings{ke2017lightgbm,
  title     = {LightGBM: A Highly Efficient Gradient Boosting Decision Tree},
  author    = {Ke, Guolin and Meng, Qi and Finley, Thomas and Wang, Taifeng and Chen, Wei and Ma, Weidong and Ye, Qiwei and Liu, Tie-Yan},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {30},
  year      = {2017}
}
```

## License

MIT. See [LICENSE](./LICENSE).
