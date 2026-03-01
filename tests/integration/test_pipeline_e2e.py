#!/usr/bin/env python3
"""
End-to-end pipeline integration test — no Docker required.

Simulates the full streaming pipeline using an in-process queue to stand in
for Kafka/Redpanda, then writes events into a temporary DuckDB and verifies
row counts before and after.

Run:
    python tests/integration/test_pipeline_e2e.py

Expected output:
    BEFORE: staging.staging_transactions rows = 0
    [Producer] Published 600 events in 60.0s simulation
    AFTER:  staging.staging_transactions rows = 600
    Fraud rows: ~6  (≈1.0%)
    ✓ E2E test PASSED
"""

from __future__ import annotations

import sys
import tempfile
import threading
import time
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import duckdb

from ingestion.simulator.schemas import TransactionEvent
from ingestion.simulator.generator import live_stream


# ── In-process Kafka stub ─────────────────────────────────────────────────────

class _InProcessBroker:
    """Thread-safe FIFO queue standing in for a single-partition Kafka topic."""

    def __init__(self) -> None:
        self._queue: deque[bytes] = deque()
        self._lock = threading.Lock()

    def produce(self, value: bytes) -> None:
        with self._lock:
            self._queue.append(value)

    def poll(self) -> bytes | None:
        with self._lock:
            return self._queue.popleft() if self._queue else None

    def __len__(self) -> int:
        with self._lock:
            return len(self._queue)


# ── DuckDB staging helpers ────────────────────────────────────────────────────

_CREATE_SCHEMA = "CREATE SCHEMA IF NOT EXISTS staging"
_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS staging.staging_transactions (
    transaction_id    VARCHAR PRIMARY KEY,
    event_timestamp   TIMESTAMP,
    ingested_at       TIMESTAMP DEFAULT now(),
    amount            DOUBLE,
    sender_account    VARCHAR,
    receiver_account  VARCHAR,
    merchant_category VARCHAR,
    device_id         VARCHAR,
    ip_geo_location   VARCHAR,
    is_fraud          INTEGER DEFAULT 0,
    kafka_offset      BIGINT
)
"""
_INSERT = """
INSERT OR IGNORE INTO staging.staging_transactions
    (transaction_id, event_timestamp, amount, sender_account,
     receiver_account, merchant_category, device_id, ip_geo_location,
     is_fraud, kafka_offset)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""


def _row_count(conn: duckdb.DuckDBPyConnection) -> int:
    try:
        return conn.execute("SELECT COUNT(*) FROM staging.staging_transactions").fetchone()[0]
    except Exception:
        return 0


# ── Producer thread ───────────────────────────────────────────────────────────

def _producer_thread(
    broker: _InProcessBroker,
    rate: float,
    duration_sec: float,
    counters: dict,
) -> None:
    interval = 1.0 / rate
    deadline = time.monotonic() + duration_sec
    sent = 0
    for event in live_stream(seed=42):
        if time.monotonic() >= deadline:
            break
        broker.produce(event.to_kafka_bytes())
        sent += 1
        time.sleep(interval)
    counters["produced"] = sent


# ── Consumer thread ───────────────────────────────────────────────────────────

def _consumer_thread(
    broker: _InProcessBroker,
    conn: duckdb.DuckDBPyConnection,
    duration_sec: float,
    counters: dict,
) -> None:
    deadline = time.monotonic() + duration_sec + 2  # +2s to drain tail
    written = 0
    offset = 0
    while time.monotonic() < deadline:
        raw = broker.poll()
        if raw is None:
            time.sleep(0.01)
            continue
        try:
            event = TransactionEvent.from_kafka_bytes(raw)
            conn.execute(_INSERT, [
                event.transaction_id,
                event.timestamp,
                event.amount,
                event.sender_account,
                event.receiver_account,
                event.merchant_category,
                event.device_id,
                event.ip_geo_location,
                event.is_fraud,
                offset,
            ])
            written += 1
            offset += 1
        except Exception as exc:
            print(f"  [consumer] skip: {exc}")
    counters["consumed"] = written


# ── Main test ─────────────────────────────────────────────────────────────────

def run_e2e_test(
    rate: float = 10.0,
    duration_sec: float = 60.0,
) -> bool:
    print("\n" + "=" * 62)
    print("  FraudGuard - End-to-End Pipeline Test (in-process Kafka)")
    print("=" * 62)
    print(f"  Rate:     {rate} events/sec")
    print(f"  Duration: {duration_sec}s")
    print(f"  Expected: ~{int(rate * duration_sec)} events\n")

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test_fraud.duckdb"
        conn = duckdb.connect(str(db_path))
        conn.execute(_CREATE_SCHEMA)
        conn.execute(_CREATE_TABLE)

        before = _row_count(conn)
        print(f"  BEFORE: staging.staging_transactions rows = {before}")
        assert before == 0, f"Expected 0 rows before, got {before}"

        broker = _InProcessBroker()
        counters: dict = {}

        # Start consumer first
        consumer = threading.Thread(
            target=_consumer_thread,
            args=(broker, conn, duration_sec, counters),
            daemon=True,
        )
        consumer.start()

        # Run producer
        t0 = time.monotonic()
        _producer_thread(broker, rate, duration_sec, counters)
        elapsed = time.monotonic() - t0
        print(f"\n  [Producer] Published {counters.get('produced', '?')} events in {elapsed:.1f}s")

        # Wait for consumer to drain
        consumer.join(timeout=duration_sec + 5)

        after = _row_count(conn)
        fraud_rows = conn.execute(
            "SELECT SUM(is_fraud) FROM staging.staging_transactions"
        ).fetchone()[0] or 0

        print(f"  AFTER:  staging.staging_transactions rows = {after:,}")
        print(f"  Fraud rows: {int(fraud_rows):,}  ({100.0 * fraud_rows / max(after, 1):.2f}%)")

        conn.close()

    # Validate
    produced = counters.get("produced", 0)
    consumed = counters.get("consumed", 0)
    assert after == consumed, f"DB rows ({after}) != consumed ({consumed})"
    assert after >= int(produced * 0.95), (
        f"Too few rows landed: {after} vs expected ≥{int(produced * 0.95)}"
    )
    assert after > 0, "No rows written to staging!"

    print("\n" + "=" * 62)
    print(f"  [PASS] E2E test PASSED  |  produced={produced}  landed={after}")
    print("=" * 62 + "\n")
    return True


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="FraudGuard in-process E2E test")
    p.add_argument("--rate", type=float, default=10.0, help="Events/sec (default: 10)")
    p.add_argument("--duration", type=float, default=60.0, help="Seconds to run (default: 60)")
    args = p.parse_args()

    ok = run_e2e_test(rate=args.rate, duration_sec=args.duration)
    sys.exit(0 if ok else 1)
