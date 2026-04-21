"""Rule engine tests."""

from __future__ import annotations

from datetime import datetime, timedelta

from checkout_fraud_detection.rules import (
    RuleEngine,
    blocklisted_bin_rule,
    default_rule_engine,
    high_risk_new_account_rule,
    impossible_geo_velocity_rule,
)


def _tx(**overrides):
    base = {
        "tx_id": "T1",
        "user_id": "U1",
        "timestamp": datetime(2026, 1, 1, 12, 0, 0),
        "amount": 100.0,
        "bin": "411111",
        "bin_country": "US",
        "billing_country": "US",
        "shipping_country": "US",
        "account_age_days": 100,
    }
    base.update(overrides)
    return base


def test_blocklisted_bin_blocks_transaction():
    engine = RuleEngine([blocklisted_bin_rule({"666666"})])
    out = engine.evaluate(_tx(bin="666666"))
    assert out["decision"] == "block"
    assert "blocklisted_bin" in out["fired_rules"]


def test_clean_transaction_passes_all_rules():
    engine = default_rule_engine()
    out = engine.evaluate(_tx())
    assert out["decision"] == "pass"
    assert out["fired_rules"] == []


def test_impossible_geo_velocity_blocks_fast_country_change():
    engine = RuleEngine([impossible_geo_velocity_rule(min_seconds_between=60)])
    ctx = {
        "last_country": "US",
        "last_timestamp": datetime(2026, 1, 1, 12, 0, 30),
    }
    out = engine.evaluate(
        _tx(
            billing_country="NG",
            timestamp=datetime(2026, 1, 1, 12, 0, 45),
        ),
        context=ctx,
    )
    assert out["decision"] == "block"


def test_high_risk_new_account_sends_to_review():
    engine = RuleEngine([high_risk_new_account_rule(amount_threshold=500)])
    out = engine.evaluate(_tx(account_age_days=0, amount=800))
    assert out["decision"] == "review"


def test_engine_short_circuits_on_block():
    called = []

    def tracker(name):
        from checkout_fraud_detection.rules import Rule

        def check(tx, ctx):
            called.append(name)
            return "pass"

        return Rule(name=name, check=check)

    engine = RuleEngine(
        [
            blocklisted_bin_rule({"666666"}),
            tracker("after_block"),
        ]
    )
    out = engine.evaluate(_tx(bin="666666"))
    assert out["decision"] == "block"
    # The downstream rule must not have run.
    assert called == []
