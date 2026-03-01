"""
Kafka / Redpanda consumer — reads TransactionEvents and persists them to
staging.staging_transactions in DuckDB.

Design choices:
  - At-least-once delivery: offset committed only after successful DuckDB upsert.
  - Batch inserts (--batch-size rows) to minimise DuckDB write overhead.
  - Dead-letter logging on schema validation failure (row skipped, not retried).
  - Idempotent upsert: INSERT OR IGNORE on transaction_id primary key.
"""

from __future__ import annotations

import logging
import signal
import time
from pathlib import Path
from typing import Any

import duckdb
from confluent_kafka import Consumer, KafkaError, KafkaException, Message

from ingestion.config.settings import get_settings
from ingestion.simulator.schemas import TransactionEvent

logger = logging.getLogger(__name__)

# ── DDL ───────────────────────────────────────────────────────────────────────

_CREATE_SCHEMA_SQL = "CREATE SCHEMA IF NOT EXISTS staging"

_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS staging.staging_transactions (
    transaction_id    VARCHAR PRIMARY KEY,
    event_timestamp   TIMESTAMP,          -- original transaction time
    ingested_at       TIMESTAMP DEFAULT now(),  -- when consumer wrote it
    amount            DOUBLE NOT NULL,
    sender_account    VARCHAR NOT NULL,
    receiver_account  VARCHAR NOT NULL,
    merchant_category VARCHAR,
    device_id         VARCHAR,
    ip_geo_location   VARCHAR,
    is_fraud          INTEGER DEFAULT 0,
    kafka_topic       VARCHAR,
    kafka_partition   INTEGER,
    kafka_offset      BIGINT
)
"""

_UPSERT_SQL = """
INSERT OR IGNORE INTO staging.staging_transactions (
    transaction_id,
    event_timestamp,
    amount,
    sender_account,
    receiver_account,
    merchant_category,
    device_id,
    ip_geo_location,
    is_fraud,
    kafka_topic,
    kafka_partition,
    kafka_offset
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""


# ── Schema bootstrapping ──────────────────────────────────────────────────────

def _ensure_staging_table(conn: duckdb.DuckDBPyConnection) -> None:
    conn.execute(_CREATE_SCHEMA_SQL)
    conn.execute(_CREATE_TABLE_SQL)
    logger.info("staging.staging_transactions table ready.")


# ── Batch writer ──────────────────────────────────────────────────────────────

def _write_batch(
    conn: duckdb.DuckDBPyConnection,
    batch: list[tuple[Any, ...]],
) -> int:
    """Insert a batch of rows; returns number of rows written."""
    if not batch:
        return 0
    conn.executemany(_UPSERT_SQL, batch)
    return len(batch)


# ── Consumer factory ──────────────────────────────────────────────────────────

def _build_consumer(bootstrap_servers: str, group_id: str, topic: str) -> Consumer:
    c = Consumer(
        {
            "bootstrap.servers": bootstrap_servers,
            "group.id": group_id,
            "auto.offset.reset": "earliest",
            "enable.auto.commit": False,       # manual commit after DuckDB write
            "max.poll.interval.ms": 300_000,
            "session.timeout.ms": 30_000,
            "fetch.min.bytes": 1,
        }
    )
    c.subscribe([topic])
    return c


# ── Main loop ─────────────────────────────────────────────────────────────────

def run_consumer(
    *,
    duration_sec: float | None = None,
    batch_size: int | None = None,
    db_path: Path | None = None,
) -> int:
    """
    Consume transaction events and land them in staging.staging_transactions.

    Args:
        duration_sec: Stop after N seconds (None = run until SIGINT).
        batch_size:   Max rows per DuckDB write transaction.
        db_path:      Override DuckDB path.

    Returns:
        0 on clean shutdown, 1 on error.
    """
    cfg = get_settings()
    resolved_db = db_path or cfg.duckdb_path
    resolved_batch = batch_size if batch_size is not None else cfg.consumer_batch_size

    conn = duckdb.connect(str(resolved_db))
    _ensure_staging_table(conn)

    consumer = _build_consumer(
        cfg.kafka_bootstrap_servers,
        cfg.kafka_consumer_group,
        cfg.kafka_transaction_topic,
    )

    logger.info(
        "Consumer started | broker=%s topic=%s group=%s db=%s",
        cfg.kafka_bootstrap_servers,
        cfg.kafka_transaction_topic,
        cfg.kafka_consumer_group,
        resolved_db,
    )

    # ── Graceful shutdown ─────────────────────────────────────────────────
    _stop = False

    def _handle_signal(sig: int, _frame: Any) -> None:
        nonlocal _stop
        logger.info("Signal %s received — shutting down consumer...", sig)
        _stop = True

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    total_written = 0
    total_skipped = 0
    batch: list[tuple[Any, ...]] = []
    last_messages: list[Message] = []

    deadline = time.monotonic() + duration_sec if duration_sec else None

    try:
        while not _stop:
            if deadline and time.monotonic() >= deadline:
                logger.info("Duration limit reached (%.0fs). Stopping.", duration_sec)
                break

            msg: Message | None = consumer.poll(timeout=cfg.consumer_poll_timeout_sec)

            if msg is None:
                # No message this poll cycle — flush any partial batch
                if batch:
                    written = _write_batch(conn, batch)
                    total_written += written
                    consumer.commit(asynchronous=False)
                    logger.debug("Flushed partial batch of %d rows (idle flush).", written)
                    batch.clear()
                    last_messages.clear()
                continue

            if msg.error():
                if msg.error().code() == KafkaError._PARTITION_EOF:
                    logger.debug("Partition EOF — waiting for new messages.")
                    continue
                raise KafkaException(msg.error())

            # ── Deserialise ───────────────────────────────────────────────
            try:
                event = TransactionEvent.from_kafka_bytes(msg.value())
            except Exception as exc:  # noqa: BLE001
                total_skipped += 1
                logger.warning(
                    "Dead-letter | offset=%s | %s | raw=%r",
                    msg.offset(),
                    exc,
                    msg.value()[:200],
                )
                consumer.commit(asynchronous=False)
                continue

            # ── Build batch row ───────────────────────────────────────────
            row = (
                event.transaction_id,
                event.timestamp,
                event.amount,
                event.sender_account,
                event.receiver_account,
                event.merchant_category,
                event.device_id,
                event.ip_geo_location,
                event.is_fraud,
                msg.topic(),
                msg.partition(),
                msg.offset(),
            )
            batch.append(row)
            last_messages.append(msg)

            # ── Flush full batch ──────────────────────────────────────────
            if len(batch) >= resolved_batch:
                written = _write_batch(conn, batch)
                total_written += written
                consumer.commit(asynchronous=False)
                logger.info(
                    "Committed batch | rows=%d | total=%d | skipped=%d",
                    written,
                    total_written,
                    total_skipped,
                )
                batch.clear()
                last_messages.clear()

    except KafkaException as exc:
        logger.error("Fatal Kafka error: %s", exc)
        return 1
    finally:
        # Flush remaining batch on shutdown
        if batch:
            written = _write_batch(conn, batch)
            total_written += written
            consumer.commit(asynchronous=False)
            logger.info("Final flush: %d rows written.", written)

        consumer.close()
        conn.close()
        logger.info(
            "Consumer shut down. Total written=%d skipped=%d",
            total_written,
            total_skipped,
        )

    return 0
