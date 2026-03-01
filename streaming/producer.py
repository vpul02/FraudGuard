#!/usr/bin/env python3
"""
streaming/producer.py — CLI entry point for the FraudGuard streaming producer.

Reads rows from raw.raw_transactions (DuckDB) OR generates live synthetic
transactions, and publishes them to the configured Redpanda/Kafka topic at a
user-specified rate.

Usage examples:
    # Replay stored rows at 10 events/sec (default)
    python streaming/producer.py

    # Live synthetic generation at 20 events/sec for 60 seconds
    python streaming/producer.py --source live --rate 20 --duration 60

    # Replay at 5 events/sec indefinitely
    python streaming/producer.py --source replay --rate 5

Environment (overrides .env):
    KAFKA_BOOTSTRAP_SERVERS   e.g. localhost:9092
    KAFKA_TRANSACTION_TOPIC   e.g. transactions
    DUCKDB_PATH               e.g. data/fraud.duckdb
    PRODUCER_RATE_PER_SEC     e.g. 10.0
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

from ingestion.kafka.producer import run_producer  # noqa: E402


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="streaming/producer.py",
        description="Publish transaction events to Redpanda/Kafka.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--source",
        choices=["live", "replay"],
        default="replay",
        help="'replay' cycles DuckDB rows; 'live' generates synthetic events. (default: replay)",
    )
    parser.add_argument(
        "--rate",
        type=float,
        default=None,
        metavar="N",
        help="Events per second (e.g. 10.0). Overrides PRODUCER_RATE_PER_SEC env var.",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        metavar="SECONDS",
        help="Stop after N seconds. Omit to run until Ctrl-C.",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=None,
        metavar="PATH",
        help="Override path to fraud.duckdb (only used when --source=replay).",
    )
    parser.add_argument(
        "--max-errors",
        type=int,
        default=10,
        help="Abort after N consecutive Kafka delivery errors. (default: 10)",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    logging.basicConfig(
        level=args.log_level,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )

    sys.exit(
        run_producer(
            source=args.source,
            rate_per_sec=args.rate,
            duration_sec=args.duration,
            max_errors=args.max_errors,
            db_path=args.db_path,
        )
    )


if __name__ == "__main__":
    main()
