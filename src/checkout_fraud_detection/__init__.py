"""Checkout fraud detection: streaming features, calibrated LightGBM, rule overlay, cost-based thresholds.

Companion code for the article at
https://productphilosophy.com/articles/real-time-fraud-detection-checkout
"""

from checkout_fraud_detection.data import generate_transactions
from checkout_fraud_detection.evaluation import (
    cost_savings,
    latency_benchmark,
    pr_auc,
    precision_at_k,
)
from checkout_fraud_detection.feature_store import RollingFeatureStore
from checkout_fraud_detection.features import (
    build_features,
    device_similarity,
    mismatch_flags,
    velocity_features,
)
from checkout_fraud_detection.model import FraudDetector
from checkout_fraud_detection.rules import Rule, RuleEngine
from checkout_fraud_detection.threshold import optimize_threshold

__all__ = [
    "FraudDetector",
    "Rule",
    "RuleEngine",
    "RollingFeatureStore",
    "build_features",
    "cost_savings",
    "device_similarity",
    "generate_transactions",
    "latency_benchmark",
    "mismatch_flags",
    "optimize_threshold",
    "pr_auc",
    "precision_at_k",
    "velocity_features",
]

__version__ = "0.1.0"
