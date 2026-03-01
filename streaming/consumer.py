#!/usr/bin/env python3
"""
streaming/consumer.py — CLI entry point for the FraudGuard streaming consumer.

Reads transaction events from the Redpanda/Kafka topic and writes them into
staging.staging_transactions in DuckDB, simulating a real-time data landing zone.

Usage examples:
    # Run indefinitely (Ctrl-C to stop)
    python streaming/consumer.py

    # Run for 60 seconds then print row-count proof
    python streaming/consumer.py --duration 60 --show-counts

    # Custom batch size and log level
    python streaming/consumer.py --batch-size 100 --log-level DEBUG

Environment (overrides .env):
    KAFKA_BOOTSTRAP_SERVERS     e.g. localhost:9092
    KAFKA_TRANSACTION_TOPIC     e.g. transactions
    KAFKA_CONSUMER_GROUP        e.g. fraud-ingestion-consumer
    DUCKDB_PATH                 e.g. data/fraud.duckdb
    CONSUMER_BATCH_SIZE         e.g. 50
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# ── Bootstrap: ensure project root is importable ──────────────────────────────
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import duckdb  # noqa: E402

from ingestion.config.settings import get_settings  # noqa: E402
from ingestion.kafka.consumer import run_consumer  # noqa: E402


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="streaming/consumer.py",
        description="Consume transaction events from Redpanda/Kafka → DuckDB staging.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        metavar="SECONDS",
        help="Stop after N seconds. Omit to run until Ctrl-C.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        metavar="N",
        help="Rows per DuckDB write transaction. Overrides CONSUMER_BATCH_SIZE.",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=None,
        metavar="PATH",
        help="Override path to fraud.duckdb.",
    )
    parser.add_argument(
        "--show-counts",
        action="store_true",
        help="After shutdown, query and print staging_transactions row counts.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return parser.parse_args()


def _show_staging_counts(db_path: Path) -> None:
    """Query and pretty-print staging_transactions stats."""
    try:
        conn = duckdb.connect(str(db_path), read_only=True)
        result = conn.execute(
            """
            SELECT
                COUNT(*)                                           AS total_rows,
                SUM(is_fraud)                                      AS fraud_rows,
                ROUND(100.0 * SUM(is_fraud) / COUNT(*), 3)        AS fraud_pct,
                MIN(ingested_at)                                   AS first_ingested,
                MAX(ingested_at)                                   AS last_ingested,
                COUNT(DISTINCT kafka_partition)                    AS partitions_seen
            FROM staging.staging_transactions
            """
        ).fetchone()
        conn.close()

        if result:
            print("\n" + "=" * 60)
            print("  staging.staging_transactions — row count proof")
            print("=" * 60)
            print(f"  Total rows       : {result[0]:,}")
            print(f"  Fraud rows       : {int(result[1] or 0):,}  ({result[2] or 0:.3f}%)")
            print(f"  First ingested   : {result[3]}")
            print(f"  Last ingested    : {result[4]}")
            print(f"  Kafka partitions : {result[5]}")
            print("=" * 60 + "\n")
        else:
            print("staging.staging_transactions is empty.")
    except Exception as exc:  # noqa: BLE001
        print(f"Could not read staging counts: {exc}")


def main() -> None:
    args = _parse_args()
    logging.basicConfig(
        level=args.log_level,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )

    cfg = get_settings()
    resolved_db = args.db_path or cfg.duckdb_path

    rc = run_consumer(
        duration_sec=args.duration,
        batch_size=args.batch_size,
        db_path=resolved_db,
    )

    if args.show_counts:
        _show_staging_counts(resolved_db)

    sys.exit(rc)


if __name__ == "__main__":
    main()
