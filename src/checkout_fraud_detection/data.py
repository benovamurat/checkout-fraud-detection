"""Synthetic checkout transaction generator.

The generator produces a pandas DataFrame of transactions with attributes
that mirror the schema of a realistic e-commerce payment event: amount,
BIN country, billing and shipping country, device fingerprint, IP, and
timestamps. Fraud is injected through several stylized patterns
(velocity bursts, country mismatch, high-amount anomalies on new
accounts) so that the detection pipeline has recoverable signal without
being trivially linearly separable.

All synthetic. No real customer data involved.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

# A small set of realistic BIN-country pairs. The BIN is a made-up
# 6-digit prefix; the country is where that prefix is actually issued in
# our synthetic world. Fraudulent transactions will often cross this
# mapping.
BIN_COUNTRIES = [
    ("411111", "US"),
    ("424242", "US"),
    ("454545", "GB"),
    ("457173", "GB"),
    ("520082", "DE"),
    ("535410", "FR"),
    ("546616", "NL"),
    ("627780", "CA"),
    ("676770", "AU"),
    ("622260", "CN"),
]

COUNTRIES = [c for _, c in BIN_COUNTRIES]
PRODUCT_CATEGORIES = [
    "electronics",
    "apparel",
    "home",
    "beauty",
    "groceries",
    "toys",
    "books",
    "gift_cards",
]

# A few BINs that the rules engine treats as high-risk. Used inside
# generate_transactions to inject a low-volume cluster of obvious fraud
# that the rule overlay should catch deterministically.
BLOCKLISTED_BINS = {"999999", "666666"}


@dataclass
class _Persona:
    user_id: str
    device_id: str
    ip: str
    billing_country: str
    shipping_country: str
    baseline_amount: float
    baseline_category: str
    account_age_days: int


def _make_persona(rng: np.random.Generator, idx: int) -> _Persona:
    country = rng.choice(COUNTRIES)
    return _Persona(
        user_id=f"U{idx:08d}",
        device_id=f"D{rng.integers(1, 10**6):06d}",
        ip=f"10.{rng.integers(0, 255)}.{rng.integers(0, 255)}.{rng.integers(0, 255)}",
        billing_country=country,
        shipping_country=country,
        baseline_amount=float(np.clip(rng.lognormal(mean=3.8, sigma=0.6), 5, 2000)),
        baseline_category=rng.choice(PRODUCT_CATEGORIES),
        account_age_days=int(rng.integers(1, 1200)),
    )


def generate_transactions(
    n: int = 100_000,
    fraud_rate: float = 0.02,
    n_users: int | None = None,
    seed: int | None = 7,
    start_time: datetime | None = None,
) -> pd.DataFrame:
    """Generate a synthetic transaction log with fraud labels.

    Parameters
    ----------
    n :
        Number of transactions.
    fraud_rate :
        Fraction of transactions that are fraudulent. Real checkout
        fraud rates are 0.1-1.0%; we default to 2% to give the
        synthetic dataset enough positive examples to train a useful
        model without resorting to enormous sample sizes.
    n_users :
        Number of distinct personas. Defaults to ``n // 25``.
    seed :
        Random seed.
    start_time :
        Timestamp of the first transaction. Defaults to 30 days ago.

    Returns
    -------
    pandas.DataFrame
        Columns: ``tx_id, user_id, timestamp, amount, currency,
        bin, bin_country, billing_country, shipping_country,
        device_id, ip, product_category, account_age_days,
        is_3ds, is_fraud``.
    """
    rng = np.random.default_rng(seed)
    if n_users is None:
        n_users = max(100, n // 25)
    if start_time is None:
        start_time = datetime(2025, 1, 1)

    personas = [_make_persona(rng, i) for i in range(n_users)]
    bin_list, bin_country_list = zip(*BIN_COUNTRIES)

    rows = []
    # Transactions flow over a 30-day window with mild diurnal noise.
    times = np.sort(rng.uniform(0, 30 * 24 * 3600, size=n))
    fraud_flags = rng.uniform(size=n) < fraud_rate

    for i in range(n):
        is_fraud = bool(fraud_flags[i])
        persona = personas[rng.integers(0, n_users)]
        ts = start_time + timedelta(seconds=float(times[i]))

        if is_fraud:
            # Fraud pattern sampling. We mix several typologies so the
            # signal is multivariate rather than a single easy axis.
            # Each pattern is realized with some probability; "weak"
            # fraud transactions look almost like legitimate ones,
            # which is the realistic case where a cost-based threshold
            # actually matters.
            pattern = rng.choice(
                ["geo_mismatch", "velocity_burst", "amount_anomaly", "new_account", "stealth"]
            )
            bin_idx = rng.integers(0, len(bin_list))
            bin_code = bin_list[bin_idx]
            bin_country = bin_country_list[bin_idx]
            billing_country = persona.billing_country
            shipping_country = persona.shipping_country
            amount = persona.baseline_amount
            account_age = persona.account_age_days
            device_id = persona.device_id
            ip = persona.ip

            if pattern == "geo_mismatch":
                # 70% of geo_mismatch frauds actually have a mismatch;
                # the rest mimic the legit cross-border edge case.
                if rng.uniform() < 0.7:
                    shipping_country = rng.choice(
                        [c for c in COUNTRIES if c != billing_country]
                    )
                if rng.uniform() < 0.7:
                    bin_country = rng.choice(
                        [c for c in COUNTRIES if c != billing_country]
                    )
            elif pattern == "velocity_burst":
                # Swap to a burned device and compress the timestamp
                # toward other fraud events.
                device_id = f"D{rng.integers(900_000, 1_000_000):06d}"
                ts = start_time + timedelta(seconds=float(times[i])) - timedelta(
                    minutes=int(rng.integers(0, 15))
                )
            elif pattern == "amount_anomaly":
                # The mean of the lognormal overlaps with the upper
                # tail of normal lognormal spending, which keeps the
                # pattern non-trivially learnable but not trivial.
                amount = float(np.clip(rng.lognormal(mean=5.5, sigma=0.5), 50, 5000))
            elif pattern == "new_account":
                account_age = int(rng.integers(0, 7))
                amount = float(np.clip(rng.lognormal(mean=5.0, sigma=0.6), 100, 2500))
            else:  # "stealth" fraud -- looks close to normal
                amount = float(
                    np.clip(
                        rng.normal(persona.baseline_amount, persona.baseline_amount * 0.3),
                        1, 5000,
                    )
                )
                # Subtle device/IP churn.
                if rng.uniform() < 0.4:
                    device_id = f"D{rng.integers(1, 10**6):06d}"

            # A small fraction of fraud comes from blocklisted BINs so
            # the rule engine demo has non-zero hits.
            if rng.uniform() < 0.05:
                bin_code = rng.choice(list(BLOCKLISTED_BINS))
                bin_country = "ZZ"
        else:
            bin_idx = rng.integers(0, len(bin_list))
            bin_code = bin_list[bin_idx]
            bin_country = bin_country_list[bin_idx]
            # Most legitimate cards issued in the cardholder country.
            if rng.uniform() < 0.9:
                bin_country = persona.billing_country
            billing_country = persona.billing_country
            shipping_country = persona.shipping_country
            amount = float(
                np.clip(rng.normal(persona.baseline_amount, persona.baseline_amount * 0.25), 1, 5000)
            )
            account_age = persona.account_age_days
            device_id = persona.device_id
            ip = persona.ip

        rows.append(
            {
                "tx_id": f"T{i:010d}",
                "user_id": persona.user_id,
                "timestamp": ts,
                "amount": amount,
                "currency": "USD",
                "bin": bin_code,
                "bin_country": bin_country,
                "billing_country": billing_country,
                "shipping_country": shipping_country,
                "device_id": device_id,
                "ip": ip,
                "product_category": persona.baseline_category
                if not is_fraud
                else rng.choice(PRODUCT_CATEGORIES),
                "account_age_days": account_age,
                "is_3ds": bool(rng.uniform() < 0.15),
                "is_fraud": int(is_fraud),
            }
        )

    df = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)
    return df
