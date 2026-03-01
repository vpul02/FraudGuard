"""
Pydantic schemas for transaction events flowing through the streaming pipeline.

These are the canonical data-contract models used by:
  - ingestion/kafka/producer.py  (serialise → JSON → Redpanda)
  - ingestion/kafka/consumer.py  (deserialise ← JSON ← Redpanda)
  - streaming/producer.py / consumer.py  (thin wrappers)
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from pydantic import BaseModel, Field, field_validator


class TransactionEvent(BaseModel):
    """
    Canonical transaction event — mirrors the raw.raw_transactions schema
    produced by data/generate_transactions.py.
    """

    transaction_id: str = Field(
        default_factory=lambda: f"TXN-{uuid.uuid4().hex[:12].upper()}",
        description="Unique transaction identifier",
    )
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(tz=timezone.utc),
        description="UTC transaction timestamp",
    )
    amount: float = Field(..., ge=0.01, le=500_000.0, description="Transaction amount (USD)")
    sender_account: str = Field(..., description="Originating account ID (C-prefixed)")
    receiver_account: str = Field(..., description="Destination account/merchant ID")
    merchant_category: str = Field(..., description="MCC code e.g. '5411', '6010'")
    device_id: str = Field(..., description="Device fingerprint")
    ip_geo_location: str = Field(..., description="ISO country/city e.g. 'US/New York'")
    is_fraud: int = Field(default=0, ge=0, le=1, description="Ground-truth fraud label")

    @field_validator("is_fraud", mode="before")
    @classmethod
    def coerce_bool_to_int(cls, v: object) -> int:
        if isinstance(v, bool):
            return int(v)
        return int(v)

    def to_kafka_bytes(self) -> bytes:
        """Serialise to UTF-8 JSON bytes for Kafka publish."""
        # model_dump_json() handles datetime → ISO string natively in Pydantic v2
        return self.model_dump_json().encode("utf-8")

    @classmethod
    def from_kafka_bytes(cls, raw: bytes) -> "TransactionEvent":
        """Deserialise from Kafka message bytes."""
        return cls.model_validate_json(raw.decode("utf-8"))

    class Config:
        json_encoders = {datetime: lambda v: v.isoformat()}
