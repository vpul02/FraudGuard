"""
Synthetic transaction generator — wraps data/generate_transactions.py logic
and exposes a streaming-friendly row iterator over raw.raw_transactions.

Two modes:
  1. Live synthetic generation  — infinite stream of fresh fake transactions.
  2. DuckDB replay              — cycles through raw.raw_transactions rows,
                                  re-stamping timestamps to "now" for realism.
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from ingestion.simulator.schemas import TransactionEvent

logger = logging.getLogger(__name__)

# ── PaySim-inspired constants (mirrors data/generate_transactions.py) ─────────

_MERCHANT_CATEGORIES: dict[str, list[str]] = {
    "PAYMENT": ["5411", "5812", "5912", "5541", "5311"],
    "TRANSFER": ["6010", "6011", "6012"],
    "CASH_IN": ["6010"],
    "CASH_OUT": ["6011"],
    "DEBIT": ["4900", "4814", "7372"],
}

_TXN_TYPE_WEIGHTS: dict[str, float] = {
    "PAYMENT": 0.50,
    "CASH_OUT": 0.20,
    "CASH_IN": 0.15,
    "TRANSFER": 0.10,
    "DEBIT": 0.05,
}

_GEO_LOCATIONS: list[str] = [
    "US/New York", "US/Los Angeles", "US/Chicago", "US/Houston", "US/Phoenix",
    "GB/London", "GB/Manchester", "DE/Berlin", "FR/Paris", "ES/Madrid",
    "BR/Sao Paulo", "MX/Mexico City", "IN/Mumbai", "NG/Lagos", "KE/Nairobi",
]

_HIGH_RISK_MCC: set[str] = {"7995", "6012", "6051", "6211"}


def _make_one(rng: np.random.Generator) -> TransactionEvent:
    """Generate a single synthetic transaction."""
    txn_type = rng.choice(
        list(_TXN_TYPE_WEIGHTS.keys()),
        p=list(_TXN_TYPE_WEIGHTS.values()),
    )
    mcc = rng.choice(_MERCHANT_CATEGORIES[txn_type])
    amount = float(np.round(np.clip(rng.lognormal(mean=3.5, sigma=1.4), 1.0, 500_000.0), 2))
    sender = f"C{rng.integers(1_000_000, 9_999_999)}"
    receiver = (
        f"M{rng.integers(1_000_000, 9_999_999)}"
        if txn_type in {"PAYMENT", "DEBIT"}
        else f"C{rng.integers(1_000_000, 9_999_999)}"
    )
    home_geo = rng.choice(_GEO_LOCATIONS)
    geo = rng.choice(_GEO_LOCATIONS) if rng.random() < 0.08 else home_geo

    # Lightweight fraud-label heuristic for live-generated rows
    fraud_score = 0.0
    if txn_type == "TRANSFER":
        fraud_score += 0.35
    if txn_type == "CASH_OUT":
        fraud_score += 0.10
    if amount > 50_000:
        fraud_score += 0.40
    elif amount > 15_000:
        fraud_score += 0.15
    if amount >= 10_000 and amount % 1000 == 0:
        fraud_score += 0.25
    if geo != home_geo:
        fraud_score += 0.20
    if mcc in _HIGH_RISK_MCC:
        fraud_score += 0.30
    fraud_score += rng.uniform(0, 0.15)
    is_fraud = int(fraud_score >= 0.65)

    return TransactionEvent(
        transaction_id=f"TXN-{uuid.uuid4().hex[:12].upper()}",
        timestamp=datetime.now(tz=timezone.utc),
        amount=amount,
        sender_account=sender,
        receiver_account=receiver,
        merchant_category=mcc,
        device_id=f"DEV-{rng.integers(100_000, 999_999)}",
        ip_geo_location=geo,
        is_fraud=is_fraud,
    )


def live_stream(seed: int | None = None) -> Iterator[TransactionEvent]:
    """
    Infinite iterator of synthetic transactions.

    Yields:
        TransactionEvent — freshly generated each call.
    """
    rng = np.random.default_rng(seed)
    while True:
        yield _make_one(rng)


def duckdb_replay_stream(
    db_path: Path,
    loop: bool = True,
) -> Iterator[TransactionEvent]:
    """
    Replay rows from raw.raw_transactions, re-stamping each timestamp to UTC now.

    Args:
        db_path: Path to fraud.duckdb.
        loop:    If True, cycles through rows indefinitely.

    Yields:
        TransactionEvent reconstructed from a stored row.
    """
    conn = duckdb.connect(str(db_path), read_only=True)
    logger.info("Opened DuckDB replay stream: %s", db_path)

    try:
        while True:
            rows: pd.DataFrame = conn.execute(
                """
                SELECT
                    transaction_id,
                    amount,
                    sender_account,
                    receiver_account,
                    merchant_category,
                    device_id,
                    ip_geo_location,
                    is_fraud
                FROM raw.raw_transactions
                ORDER BY timestamp
                """
            ).fetchdf()

            if rows.empty:
                logger.warning("raw.raw_transactions is empty — nothing to replay.")
                return

            for _, row in rows.iterrows():
                yield TransactionEvent(
                    transaction_id=row["transaction_id"],
                    timestamp=datetime.now(tz=timezone.utc),
                    amount=float(row["amount"]),
                    sender_account=str(row["sender_account"]),
                    receiver_account=str(row["receiver_account"]),
                    merchant_category=str(row["merchant_category"]),
                    device_id=str(row["device_id"]),
                    ip_geo_location=str(row["ip_geo_location"]),
                    is_fraud=int(row["is_fraud"]),
                )

            if not loop:
                break

            logger.debug("Replay: looping back to first row.")
    finally:
        conn.close()
