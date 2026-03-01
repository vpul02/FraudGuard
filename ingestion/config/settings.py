"""
Ingestion layer settings — loaded from environment variables / .env file.

Usage:
    from ingestion.config.settings import get_settings
    cfg = get_settings()
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class IngestionSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── Kafka / Redpanda ──────────────────────────────────────────────────
    kafka_bootstrap_servers: str = Field(
        default="localhost:9092",
        alias="KAFKA_BOOTSTRAP_SERVERS",
    )
    kafka_transaction_topic: str = Field(
        default="transactions",
        alias="KAFKA_TRANSACTION_TOPIC",
    )
    kafka_consumer_group: str = Field(
        default="fraud-ingestion-consumer",
        alias="KAFKA_CONSUMER_GROUP",
    )

    # ── DuckDB ────────────────────────────────────────────────────────────
    duckdb_path: Path = Field(
        default=Path("data/fraud.duckdb"),
        alias="DUCKDB_PATH",
    )

    # ── Producer tuning ───────────────────────────────────────────────────
    producer_rate_per_sec: float = Field(
        default=10.0,
        alias="PRODUCER_RATE_PER_SEC",
        ge=0.1,
        le=1_000.0,
    )

    # ── Consumer / staging ────────────────────────────────────────────────
    consumer_batch_size: int = Field(
        default=50,
        alias="CONSUMER_BATCH_SIZE",
    )
    consumer_poll_timeout_sec: float = Field(
        default=1.0,
        alias="CONSUMER_POLL_TIMEOUT_SEC",
    )

    # ── Logging ───────────────────────────────────────────────────────────
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")


@lru_cache(maxsize=1)
def get_settings() -> IngestionSettings:
    return IngestionSettings()
