"""Rule-based overlay for hard blocks.

The production architecture described in the article runs rules and
ML in parallel. Rules catch deterministic, known-bad patterns that do
not need probabilistic scoring: blocklisted BINs, impossible geo
velocity, sanctioned countries, and so on. A rule hit produces an
immediate block regardless of the model score.

The design here is intentionally small. Each :class:`Rule` is a
callable plus a name and severity. The :class:`RuleEngine` evaluates
rules in order and short-circuits on the first hard block, which keeps
the per-transaction latency bounded.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Iterable, Mapping, Sequence


# A decision a rule can emit. "pass" means the rule declined to act.
# "review" routes to manual review without blocking. "block" stops the
# transaction.
Decision = str  # "pass" | "review" | "block"


@dataclass
class Rule:
    name: str
    check: Callable[[Mapping, Mapping | None], Decision]
    severity: str = "block"  # "block" or "review"

    def evaluate(
        self, tx: Mapping, context: Mapping | None = None
    ) -> Decision:
        return self.check(tx, context)


@dataclass
class RuleEngine:
    """Ordered collection of rules evaluated per transaction."""

    rules: Sequence[Rule] = field(default_factory=list)

    def evaluate(
        self, tx: Mapping, context: Mapping | None = None
    ) -> dict:
        """Return the worst outcome across all rules.

        ``block`` dominates ``review`` dominates ``pass``. The output
        includes the names of every rule that fired, which is what a
        decision orchestrator would log for audit and dispute.
        """
        decision = "pass"
        fired: list[str] = []
        for rule in self.rules:
            outcome = rule.evaluate(tx, context)
            if outcome in {"block", "review"}:
                fired.append(rule.name)
                if outcome == "block":
                    decision = "block"
                    # Short-circuit: further rules cannot make this
                    # worse, and we want the latency floor.
                    break
                if decision == "pass":
                    decision = "review"
        return {"decision": decision, "fired_rules": fired}


# ---------------------------------------------------------------------------
# Out-of-the-box rules
# ---------------------------------------------------------------------------
def blocklisted_bin_rule(blocklist: Iterable[str]) -> Rule:
    blocklist = set(blocklist)

    def check(tx: Mapping, _: Mapping | None) -> Decision:
        return "block" if tx.get("bin") in blocklist else "pass"

    return Rule(name="blocklisted_bin", check=check, severity="block")


def impossible_geo_velocity_rule(
    min_seconds_between: float = 60.0,
) -> Rule:
    """Flag when the same user transacts across two distant countries too fast.

    ``context`` must carry ``last_country`` (the billing country of
    the most recent prior transaction for this user) and
    ``last_timestamp`` (its timestamp). If the current transaction is
    from a different country within the time threshold, the rule
    blocks -- no commercial jetliner crosses continents in a minute.
    """

    def check(tx: Mapping, context: Mapping | None) -> Decision:
        if not context:
            return "pass"
        last_country = context.get("last_country")
        last_ts = context.get("last_timestamp")
        if last_country is None or last_ts is None:
            return "pass"
        current_country = tx.get("billing_country")
        if last_country == current_country:
            return "pass"
        delta = (tx["timestamp"] - last_ts).total_seconds()
        return "block" if delta < min_seconds_between else "pass"

    return Rule(
        name="impossible_geo_velocity", check=check, severity="block"
    )


def high_risk_new_account_rule(
    amount_threshold: float = 1000.0, account_age_days: int = 1
) -> Rule:
    """Review path: large amount on an account created within a day."""

    def check(tx: Mapping, _: Mapping | None) -> Decision:
        if (
            tx.get("account_age_days", 999) <= account_age_days
            and tx.get("amount", 0) >= amount_threshold
        ):
            return "review"
        return "pass"

    return Rule(
        name="high_risk_new_account", check=check, severity="review"
    )


def default_rule_engine(
    blocklist: Iterable[str] | None = None,
) -> RuleEngine:
    """A sensible starter set wired up in the order the article suggests."""
    if blocklist is None:
        blocklist = {"999999", "666666"}
    return RuleEngine(
        rules=[
            blocklisted_bin_rule(blocklist),
            impossible_geo_velocity_rule(),
            high_risk_new_account_rule(),
        ]
    )
