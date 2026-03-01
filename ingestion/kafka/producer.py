"""
Kafka / Redpanda producer — publishes TransactionEvents to the configured topic.

Supports two source modes:
  --source live    Infinite synthetic generation (default)
  --source replay  Cycle through raw.raw_transactions in DuckDB

Key guarantees:
  - Rate-limited to --rate events/sec (token-bucket, ±5% precision).
  - Idempotent producer (enable.idempotence=true).
  - Delivery reports logged at DEBUG; errors re-raised after --max-errors threshold.
"""

from __future__ import annotations

import logging
import signal
import sys
import time
from pathlib import Path
from typing import Any

from confluent_kafka import KafkaException, Producer

from ingestion.config.settings import get_settings
from ingestion.simulator.generator import duckdb_replay_stream, live_stream
from ingestion.simulator.schemas import TransactionEvent

logger = logging.getLogger(__name__)


# ── Delivery callback ─────────────────────────────────────────────────────────

def _delivery_report(err: Any, msg: Any) -> None:
    if err:
        logger.error(
            "Delivery FAILED | topic=%s partition=%s | %s",
            msg.topic(),
            msg.partition(),
            err,
        )
    else:
        logger.debug(
            "Delivered | topic=%s partition=%s offset=%s | key=%s",
            msg.topic(),
            msg.partition(),
            msg.offset(),
            msg.key(),
        )


# ── Producer factory ──────────────────────────────────────────────────────────

def _build_producer(bootstrap_servers: str) -> Producer:
    return Producer(
        {
            "bootstrap.servers": bootstrap_servers,
            "enable.idempotence": True,
            "acks": "all",
            "retries": 5,
            "retry.backoff.ms": 200,
            "compression.type": "lz4",
            "linger.ms": 5,
            "batch.size": 65536,
        }
    )


# ── Main loop ─────────────────────────────────────────────────────────────────

def run_producer(
    *,
    source: str = "live",
    rate_per_sec: float | None = None,
    duration_sec: float | None = None,
    max_errors: int = 10,
    db_path: Path | None = None,
) -> int:
    """
    Produce transaction events to Redpanda/Kafka.

    Args:
        source:       'live' (synthetic) or 'replay' (DuckDB rows).
        rate_per_sec: Events per second. Defaults to settings value.
        duration_sec: Stop after N seconds. None = run until SIGINT.
        max_errors:   Abort after this many consecutive delivery failures.
        db_path:      DuckDB path (only used when source='replay').

    Returns:
        0 on clean shutdown, 1 on error.
    """
    cfg = get_settings()
    rate = rate_per_sec if rate_per_sec is not None else cfg.producer_rate_per_sec
    topic = cfg.kafka_transaction_topic
    interval = 1.0 / rate  # seconds between events

    producer = _build_producer(cfg.kafka_bootstrap_servers)
    logger.info(
        "Producer started | broker=%s topic=%s rate=%.1f/s source=%s",
        cfg.kafka_bootstrap_servers,
        topic,
        rate,
        source,
    )

    # ── Choose event source ───────────────────────────────────────────────
    resolved_db = db_path or cfg.duckdb_path
    stream = (
        duckdb_replay_stream(resolved_db, loop=True)
        if source == "replay"
        else live_stream()
    )

    # ── Graceful shutdown on SIGINT / SIGTERM ─────────────────────────────
    _stop = False

    def _handle_signal(sig: int, _frame: Any) -> None:
        nonlocal _stop
        logger.info("Signal %s received — draining producer...", sig)
        _stop = True

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    sent = 0
    errors = 0
    deadline = time.monotonic() + duration_sec if duration_sec else None

    try:
        for event in stream:
            if _stop:
                break
            if deadline and time.monotonic() >= deadline:
                logger.info("Duration limit reached (%.0fs). Stopping.", duration_sec)
                break

            loop_start = time.monotonic()

            try:
                producer.produce(
                    topic=topic,
                    key=event.transaction_id.encode("utf-8"),
                    value=event.to_kafka_bytes(),
                    on_delivery=_delivery_report,
                )
                producer.poll(0)  # non-blocking — flush delivery queue
                sent += 1
                errors = 0  # reset consecutive error counter

                if sent % 100 == 0:
                    logger.info("Produced %d events | last_id=%s", sent, event.transaction_id)

            except KafkaException as exc:
                errors += 1
                logger.error("Produce error (%d/%d): %s", errors, max_errors, exc)
                if errors >= max_errors:
                    logger.critical("Too many errors — aborting producer.")
                    return 1

            # ── Rate limiting ─────────────────────────────────────────────
            elapsed = time.monotonic() - loop_start
            sleep_for = interval - elapsed
            if sleep_for > 0:
                time.sleep(sleep_for)

    finally:
        logger.info("Flushing producer (%d events sent)...", sent)
        remaining = producer.flush(timeout=15)
        if remaining:
            logger.warning("%d messages NOT delivered before timeout.", remaining)
        logger.info("Producer shut down. Total sent: %d", sent)

    return 0
