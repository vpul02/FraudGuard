"""
Validate the raw_transactions table in DuckDB.

Usage:
    python data/validate_transactions.py
    python data/validate_transactions.py --db-path data/fraud.duckdb
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import duckdb

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "fraud.duckdb"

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

MIN_FRAUD_RATE = 0.005
MAX_FRAUD_RATE = 0.02
MIN_ROWS = 1_000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate raw_transactions in DuckDB")
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--min-rows", type=int, default=MIN_ROWS)
    return parser.parse_args()


def validate(db_path: Path, min_rows: int) -> dict:
    """Run all validation checks; raises AssertionError on failure."""
    assert db_path.exists(), f"Database not found: {db_path}"

    conn = duckdb.connect(str(db_path), read_only=True)

    # Table exists
    tables = conn.execute(
        """
        SELECT table_name FROM information_schema.tables
        WHERE table_schema = 'raw' AND table_name = 'raw_transactions'
        """
    ).fetchall()
    assert tables, "Table raw.raw_transactions does not exist"

    # Schema columns
    columns = conn.execute(
        """
        SELECT column_name FROM information_schema.columns
        WHERE table_schema = 'raw' AND table_name = 'raw_transactions'
        ORDER BY ordinal_position
        """
    ).fetchdf()["column_name"].tolist()
    for col in REQUIRED_COLUMNS:
        assert col in columns, f"Missing column: {col}"

    # Row count
    row_count = conn.execute("SELECT COUNT(*) FROM raw.raw_transactions").fetchone()[0]
    assert row_count >= min_rows, f"Row count {row_count} below minimum {min_rows}"

    # Null checks on required columns
    for col in REQUIRED_COLUMNS:
        null_count = conn.execute(
            f"SELECT COUNT(*) FROM raw.raw_transactions WHERE {col} IS NULL"
        ).fetchone()[0]
        assert null_count == 0, f"Column {col} has {null_count} NULL values"

    # Unique transaction_id
    distinct_ids = conn.execute(
        "SELECT COUNT(DISTINCT transaction_id) FROM raw.raw_transactions"
    ).fetchone()[0]
    assert distinct_ids == row_count, (
        f"transaction_id not unique: {distinct_ids} distinct vs {row_count} rows"
    )

    # Label balance
    fraud_stats = conn.execute(
        """
        SELECT
            SUM(is_fraud) AS fraud_count,
            COUNT(*) - SUM(is_fraud) AS legit_count,
            AVG(is_fraud::DOUBLE) AS fraud_rate
        FROM raw.raw_transactions
        """
    ).fetchone()
    fraud_count, legit_count, fraud_rate = fraud_stats

    assert fraud_count > 0, "No fraud transactions found (is_fraud=1)"
    assert legit_count > 0, "No legitimate transactions found (is_fraud=0)"

    invalid_labels = conn.execute(
        "SELECT COUNT(*) FROM raw.raw_transactions WHERE is_fraud NOT IN (0, 1)"
    ).fetchone()[0]
    assert invalid_labels == 0, f"Found {invalid_labels} rows with invalid is_fraud values"

    assert MIN_FRAUD_RATE <= fraud_rate <= MAX_FRAUD_RATE, (
        f"Fraud rate {fraud_rate:.4%} outside expected range "
        f"[{MIN_FRAUD_RATE:.2%}, {MAX_FRAUD_RATE:.2%}]"
    )

    # Amount sanity
    bad_amounts = conn.execute(
        "SELECT COUNT(*) FROM raw.raw_transactions WHERE amount <= 0"
    ).fetchone()[0]
    assert bad_amounts == 0, f"Found {bad_amounts} rows with amount <= 0"

    # Summary stats for reporting
    summary = conn.execute(
        """
        SELECT
            MIN(timestamp) AS min_ts,
            MAX(timestamp) AS max_ts,
            MIN(amount) AS min_amount,
            MAX(amount) AS max_amount,
            AVG(amount) AS avg_amount,
            MEDIAN(amount) AS median_amount,
            COUNT(DISTINCT sender_account) AS unique_senders,
            COUNT(DISTINCT receiver_account) AS unique_receivers,
            COUNT(DISTINCT merchant_category) AS unique_mcc,
            COUNT(DISTINCT ip_geo_location) AS unique_geos
        FROM raw.raw_transactions
        """
    ).fetchdf().iloc[0].to_dict()

    schema = conn.execute("DESCRIBE raw.raw_transactions").fetchdf()

    conn.close()

    return {
        "row_count": row_count,
        "fraud_count": int(fraud_count),
        "legit_count": int(legit_count),
        "fraud_rate": float(fraud_rate),
        "columns": columns,
        "summary": summary,
        "schema": schema,
    }


def main() -> int:
    args = parse_args()
    print(f"Validating {args.db_path} ...")

    try:
        result = validate(args.db_path, args.min_rows)
    except AssertionError as exc:
        print(f"VALIDATION FAILED: {exc}")
        return 1

    s = result["summary"]
    print("VALIDATION PASSED")
    print(f"  Rows:          {result['row_count']:,}")
    print(f"  Fraud:         {result['fraud_count']:,} ({result['fraud_rate']:.3%})")
    print(f"  Legitimate:    {result['legit_count']:,}")
    print(f"  Time range:    {s['min_ts']} -> {s['max_ts']}")
    print(f"  Amount range:  ${s['min_amount']:.2f} - ${s['max_amount']:,.2f}")
    print(f"  Avg / median:  ${s['avg_amount']:.2f} / ${s['median_amount']:.2f}")
    print(f"  Senders:       {s['unique_senders']:,}")
    print(f"  Receivers:     {s['unique_receivers']:,}")
    print(f"  MCC codes:     {s['unique_mcc']}")
    print(f"  Geo locations: {s['unique_geos']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
