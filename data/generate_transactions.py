"""
Generate a PaySim-inspired synthetic transaction dataset and load it into DuckDB.

PaySim (Lopez-Rojas et al., 2016) is only distributed via Kaggle and requires
authentication. This script produces a statistically realistic synthetic
alternative that mirrors PaySim characteristics:

  - Right-skewed amount distribution (log-normal)
  - Mobile-money transaction mix (PAYMENT, TRANSFER, CASH_IN, CASH_OUT, DEBIT)
  - Fraud concentrated in TRANSFER / high-value flows (~0.5–2% fraud rate)
  - Account IDs in C/M prefix style

Usage:
    python data/generate_transactions.py
    python data/generate_transactions.py --rows 500000 --fraud-rate 0.01
"""

from __future__ import annotations

import argparse
import sys
import uuid
from datetime import datetime, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# PaySim-inspired constants
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "fraud.duckdb"
DEFAULT_CSV_PATH = PROJECT_ROOT / "data" / "processed" / "transactions.csv"

# Merchant category codes mapped from PaySim transaction types + MCC groups
MERCHANT_CATEGORIES = {
    "PAYMENT": ["5411", "5812", "5912", "5541", "5311"],  # grocery, dining, pharmacy, gas, dept store
    "TRANSFER": ["6010", "6011", "6012"],                  # financial institutions
    "CASH_IN": ["6010"],
    "CASH_OUT": ["6011"],
    "DEBIT": ["4900", "4814", "7372"],                      # utilities, telecom, software
}

TXN_TYPE_WEIGHTS = {
    "PAYMENT": 0.50,
    "CASH_OUT": 0.20,
    "CASH_IN": 0.15,
    "TRANSFER": 0.10,
    "DEBIT": 0.05,
}

GEO_LOCATIONS = [
    "US/New York", "US/Los Angeles", "US/Chicago", "US/Houston", "US/Phoenix",
    "US/Philadelphia", "US/San Antonio", "US/San Diego", "US/Dallas", "US/Austin",
    "GB/London", "GB/Manchester", "DE/Berlin", "FR/Paris", "ES/Madrid",
    "BR/Sao Paulo", "MX/Mexico City", "IN/Mumbai", "NG/Lagos", "KE/Nairobi",
]

HIGH_RISK_MCC = {"7995", "6012", "6051", "6211"}  # gambling, crypto-adjacent, quasi-cash

REQUIRED_COLUMNS = [
    "transaction_id",
    "timestamp",
    "amount",
    "sender_account",
    "receiver_account",
    "merchant_category",
    "device_id",
    "ip_geo_location",
    "is_fraud",
]

PAYSIM_KAGGLE_URL = "https://www.kaggle.com/datasets/ealaxi/paysim1"


def _sample_amounts(rng: np.random.Generator, n: int) -> np.ndarray:
    """Log-normal amounts calibrated to PaySim-like distribution."""
    # PaySim median ~₹ (unitless) ~40k with heavy tail; scale to USD-like range
    raw = rng.lognormal(mean=3.5, sigma=1.4, size=n)
    amounts = np.clip(raw, 1.0, 500_000.0)
    # Round small amounts to cents
    return np.round(amounts, 2)


def _assign_fraud(
    rng: np.random.Generator,
    txn_types: np.ndarray,
    amounts: np.ndarray,
    geo: np.ndarray,
    home_geo: np.ndarray,
    mcc: np.ndarray,
    target_rate: float,
) -> np.ndarray:
    """
    Assign fraud labels using PaySim-like risk signals, then calibrate to
    target fraud rate via score threshold.
    """
    n = len(txn_types)
    scores = np.zeros(n, dtype=np.float64)

    # PaySim: fraud overwhelmingly in TRANSFER
    scores += np.where(txn_types == "TRANSFER", 0.35, 0.0)
    scores += np.where(txn_types == "CASH_OUT", 0.10, 0.0)

    # High-value transactions
    amount_p95 = np.percentile(amounts, 95)
    amount_p99 = np.percentile(amounts, 99)
    scores += np.where(amounts >= amount_p99, 0.40, 0.0)
    scores += np.where((amounts >= amount_p95) & (amounts < amount_p99), 0.15, 0.0)

    # Round-amount large transfers (structuring pattern)
    scores += np.where(
        (amounts >= 10_000) & (amounts % 1000 == 0),
        0.25,
        0.0,
    )

    # Geo mismatch
    scores += np.where(geo != home_geo, 0.20, 0.0)

    # High-risk merchant category
    scores += np.where(np.isin(mcc, list(HIGH_RISK_MCC)), 0.30, 0.0)

    # Random noise
    scores += rng.uniform(0, 0.15, size=n)

    # Threshold to hit target fraud rate
    threshold = np.quantile(scores, 1.0 - target_rate)
    is_fraud = (scores >= threshold).astype(np.int8)

    # Ensure at least some fraud exists
    if is_fraud.sum() == 0:
        top_idx = np.argsort(scores)[-max(1, int(n * target_rate)) :]
        is_fraud[top_idx] = 1

    return is_fraud


def generate_transactions(
    n_rows: int,
    fraud_rate: float,
    seed: int,
    start_date: datetime,
    duration_days: int,
) -> pd.DataFrame:
    """Build a PaySim-inspired synthetic transaction DataFrame."""
    rng = np.random.default_rng(seed)

    txn_types = rng.choice(
        list(TXN_TYPE_WEIGHTS.keys()),
        size=n_rows,
        p=list(TXN_TYPE_WEIGHTS.values()),
    )

    # Timestamps uniformly over the simulation window
    start_ts = int(start_date.timestamp())
    end_ts = int((start_date + timedelta(days=duration_days)).timestamp())
    timestamps = pd.to_datetime(
        rng.integers(start_ts, end_ts, size=n_rows), unit="s", utc=True
    )

    amounts = _sample_amounts(rng, n_rows)

    n_customers = max(5_000, n_rows // 40)
    n_merchants = max(500, n_rows // 400)
    customer_ids = [f"C{rng.integers(1_000_000, 9_999_999)}" for _ in range(n_customers)]
    merchant_ids = [f"M{rng.integers(1_000_000, 9_999_999)}" for _ in range(n_merchants)]

    senders = rng.choice(customer_ids, size=n_rows)
    is_merchant_txn = np.isin(txn_types, ["PAYMENT", "DEBIT"])
    receivers = np.empty(n_rows, dtype=object)
    receivers[is_merchant_txn] = rng.choice(merchant_ids, size=int(is_merchant_txn.sum()))
    receivers[~is_merchant_txn] = rng.choice(customer_ids, size=int((~is_merchant_txn).sum()))

    mcc_codes = np.empty(n_rows, dtype=object)
    for txn_type, codes in MERCHANT_CATEGORIES.items():
        mask = txn_types == txn_type
        mcc_codes[mask] = rng.choice(codes, size=int(mask.sum()))

    # Device and geo — each sender has a "home" geo
    sender_to_home = {
        acct: GEO_LOCATIONS[i % len(GEO_LOCATIONS)]
        for i, acct in enumerate(customer_ids)
    }
    home_geos = np.array([sender_to_home[s] for s in senders])

    # 8% of transactions use a geo different from sender home (organic travel + fraud signal)
    geo = home_geos.copy()
    mismatch_mask = rng.random(n_rows) < 0.08
    geo[mismatch_mask] = rng.choice(GEO_LOCATIONS, size=int(mismatch_mask.sum()))

    device_ids = [f"DEV-{d}" for d in rng.integers(100_000, 999_999, size=n_rows)]

    is_fraud = _assign_fraud(rng, txn_types, amounts, geo, home_geos, np.array(mcc_codes), fraud_rate)

    # Fraud transactions tend to be higher value — boost amount for confirmed fraud
    fraud_mask = is_fraud == 1
    amounts[fraud_mask] = np.maximum(
        amounts[fraud_mask],
        rng.lognormal(mean=5.0, sigma=1.2, size=int(fraud_mask.sum())),
    )
    amounts = np.round(amounts, 2)

    df = pd.DataFrame(
        {
            "transaction_id": [f"TXN-{uuid.uuid4().hex[:12].upper()}" for _ in range(n_rows)],
            "timestamp": timestamps,
            "amount": amounts,
            "sender_account": senders,
            "receiver_account": receivers,
            "merchant_category": mcc_codes,
            "device_id": device_ids,
            "ip_geo_location": geo,
            "is_fraud": is_fraud,
        }
    )

    return df


def try_download_paysim() -> pd.DataFrame | None:
    """
    Attempt to locate a local PaySim CSV. Public direct download is not
    available without Kaggle credentials.
    """
    candidates = [
        PROJECT_ROOT / "data" / "raw" / "PS_20174392719_1491204439457_log.csv",
        PROJECT_ROOT / "data" / "raw" / "paysim.csv",
    ]
    for path in candidates:
        if path.exists():
            print(f"Found local PaySim file: {path}")
            raw = pd.read_csv(path)
            return _map_paysim_to_schema(raw)
    return None


def _map_paysim_to_schema(raw: pd.DataFrame) -> pd.DataFrame:
    """Map PaySim columns to the project schema."""
    mcc_map = {
        "PAYMENT": "5411",
        "TRANSFER": "6010",
        "CASH_IN": "6010",
        "CASH_OUT": "6011",
        "DEBIT": "4900",
    }
    base = datetime(2024, 1, 1)
    return pd.DataFrame(
        {
            "transaction_id": [f"TXN-PAYSIM-{i:08d}" for i in range(len(raw))],
            "timestamp": pd.to_datetime(base + pd.to_timedelta(raw["step"], unit="h"), utc=True),
            "amount": raw["amount"].astype(float),
            "sender_account": raw["nameOrig"].astype(str),
            "receiver_account": raw["nameDest"].astype(str),
            "merchant_category": raw["type"].map(mcc_map).fillna("6010"),
            "device_id": [f"DEV-PAYSIM-{i % 100_000:05d}" for i in range(len(raw))],
            "ip_geo_location": "US/New York",  # PaySim has no geo; placeholder
            "is_fraud": raw["isFraud"].astype(np.int8),
        }
    )


def load_to_duckdb(df: pd.DataFrame, db_path: Path) -> duckdb.DuckDBPyConnection:
    """Create/replace raw_transactions table in DuckDB."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = duckdb.connect(str(db_path))

    conn.execute("CREATE SCHEMA IF NOT EXISTS raw")
    conn.execute("DROP TABLE IF EXISTS raw.raw_transactions")
    conn.register("_txn_df", df)
    conn.execute(
        """
        CREATE TABLE raw.raw_transactions AS
        SELECT
            transaction_id::VARCHAR       AS transaction_id,
            timestamp::TIMESTAMP          AS timestamp,
            amount::DOUBLE                AS amount,
            sender_account::VARCHAR       AS sender_account,
            receiver_account::VARCHAR     AS receiver_account,
            merchant_category::VARCHAR    AS merchant_category,
            device_id::VARCHAR            AS device_id,
            ip_geo_location::VARCHAR      AS ip_geo_location,
            is_fraud::INTEGER             AS is_fraud
        FROM _txn_df
        """
    )
    conn.unregister("_txn_df")
    return conn


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate fraud detection transactions")
    parser.add_argument("--rows", type=int, default=200_000, help="Number of transactions")
    parser.add_argument(
        "--fraud-rate",
        type=float,
        default=0.01,
        help="Target fraud rate (0.005–0.02 recommended)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--csv-path", type=Path, default=DEFAULT_CSV_PATH)
    parser.add_argument("--duration-days", type=int, default=30)
    parser.add_argument(
        "--use-paysim",
        action="store_true",
        help=f"Use local PaySim CSV if present (download from {PAYSIM_KAGGLE_URL})",
    )
    parser.add_argument("--no-csv", action="store_true", help="Skip CSV export")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if not 0.001 <= args.fraud_rate <= 0.05:
        print("Warning: fraud-rate outside typical range (0.5–2%); proceeding anyway.")

    df: pd.DataFrame | None = None
    source = "synthetic_paysim"

    if args.use_paysim:
        df = try_download_paysim()
        if df is not None:
            source = "paysim_local"
        else:
            print(
                f"No local PaySim CSV found. Download from:\n  {PAYSIM_KAGGLE_URL}\n"
                f"Place at data/raw/PS_20174392719_1491204439457_log.csv\n"
                "Falling back to synthetic generation."
            )

    if df is None:
        print(
            f"Generating {args.rows:,} synthetic PaySim-style transactions "
            f"(fraud_rate={args.fraud_rate:.2%}, seed={args.seed})..."
        )
        df = generate_transactions(
            n_rows=args.rows,
            fraud_rate=args.fraud_rate,
            seed=args.seed,
            start_date=datetime(2024, 1, 1),
            duration_days=args.duration_days,
        )

    # Export CSV
    if not args.no_csv:
        args.csv_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.csv_path, index=False)
        print(f"CSV written: {args.csv_path}")

    # Load DuckDB
    conn = load_to_duckdb(df, args.db_path)
    row_count = conn.execute("SELECT COUNT(*) FROM raw.raw_transactions").fetchone()[0]
    fraud_count = conn.execute(
        "SELECT SUM(is_fraud) FROM raw.raw_transactions"
    ).fetchone()[0]
    conn.close()

    print(f"DuckDB loaded: {args.db_path}")
    print(f"  Table: raw.raw_transactions")
    print(f"  Rows:  {row_count:,}")
    print(f"  Fraud: {fraud_count:,} ({fraud_count / row_count:.3%})")
    print(f"  Source: {source}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
