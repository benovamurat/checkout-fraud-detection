"""Optional FastAPI scoring service.

Import is deferred so that ``checkout_fraud_detection`` can be used
without installing the ``[service]`` extras. The service exposes a
single ``POST /score`` endpoint that accepts a transaction payload,
runs the rule engine, then the calibrated ML model, and returns a
decision object plus the measured latency.

Run with::

    pip install checkout-fraud-detection[service]
    uvicorn checkout_fraud_detection.service:build_default_app \\
        --factory --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from checkout_fraud_detection.features import build_features
from checkout_fraud_detection.model import FraudDetector
from checkout_fraud_detection.rules import RuleEngine, default_rule_engine


def _require_fastapi():
    try:
        from fastapi import FastAPI, HTTPException  # noqa: F401
        from pydantic import BaseModel  # noqa: F401
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "FastAPI is an optional dependency. Install with "
            "`pip install checkout-fraud-detection[service]` to use the "
            "scoring service."
        ) from exc


def build_app(
    detector: FraudDetector,
    rule_engine: RuleEngine | None = None,
    threshold: float = 0.5,
    history: pd.DataFrame | None = None,
) -> Any:
    """Construct a FastAPI application wired to ``detector``.

    Parameters
    ----------
    detector :
        A fitted :class:`FraudDetector`.
    rule_engine :
        Optional :class:`RuleEngine`. Defaults to
        :func:`default_rule_engine`.
    threshold :
        Decision threshold on the calibrated probability. Prefer the
        one emitted by :func:`optimize_threshold`.
    history :
        Optional history frame used to build rolling features for
        incoming transactions. If omitted, the service scores each
        transaction with empty history -- useful for smoke tests but
        not accurate for production use.
    """
    _require_fastapi()
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel, Field

    if rule_engine is None:
        rule_engine = default_rule_engine()
    if history is None:
        history = pd.DataFrame(
            columns=[
                "tx_id",
                "user_id",
                "timestamp",
                "amount",
                "device_id",
                "ip",
            ]
        )

    class TransactionPayload(BaseModel):
        tx_id: str
        user_id: str
        timestamp: datetime
        amount: float
        currency: str = "USD"
        bin: str
        bin_country: str
        billing_country: str
        shipping_country: str
        device_id: str
        ip: str
        product_category: str = "unknown"
        account_age_days: int = 0
        is_3ds: bool = False

    class ScoreResponse(BaseModel):
        tx_id: str
        decision: str
        rule_decision: str
        fired_rules: list[str]
        fraud_score: float
        threshold: float
        latency_ms: float = Field(..., description="Scoring wall time")

    app = FastAPI(title="Checkout Fraud Detection", version="0.1.0")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.post("/score", response_model=ScoreResponse)
    def score(payload: TransactionPayload) -> ScoreResponse:
        t0 = time.perf_counter()
        tx = payload.model_dump()
        rule_outcome = rule_engine.evaluate(tx)
        if rule_outcome["decision"] == "block":
            elapsed = (time.perf_counter() - t0) * 1000.0
            return ScoreResponse(
                tx_id=payload.tx_id,
                decision="block",
                rule_decision="block",
                fired_rules=rule_outcome["fired_rules"],
                fraud_score=1.0,
                threshold=threshold,
                latency_ms=elapsed,
            )
        tx_df = pd.DataFrame([tx])
        try:
            feats = build_features(tx_df, history)
            score_val = float(detector.predict_proba(feats)[0])
        except Exception as exc:  # pragma: no cover
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        model_decision = "block" if score_val >= threshold else "accept"
        if rule_outcome["decision"] == "review" and model_decision == "accept":
            final = "review"
        else:
            final = model_decision
        elapsed = (time.perf_counter() - t0) * 1000.0
        return ScoreResponse(
            tx_id=payload.tx_id,
            decision=final,
            rule_decision=rule_outcome["decision"],
            fired_rules=rule_outcome["fired_rules"],
            fraud_score=score_val,
            threshold=threshold,
            latency_ms=elapsed,
        )

    return app


def build_default_app() -> Any:
    """Factory entry point for `uvicorn --factory`.

    Looks for a pickled :class:`FraudDetector` at
    ``./artifacts/fraud_detector.pkl``. Intended for demos.
    """
    _require_fastapi()
    model_path = Path("artifacts/fraud_detector.pkl")
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model artifact not found at {model_path}. "
            "Run examples/quickstart.py first."
        )
    detector = FraudDetector.load(model_path)
    return build_app(detector)
