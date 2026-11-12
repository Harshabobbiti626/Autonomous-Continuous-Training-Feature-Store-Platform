"""Unit tests for Confluent Schema Registry event contracts and wire framing."""

from __future__ import annotations

import json
import struct
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import BaseModel

from mlops_common.config import PlatformSettings
from mlops_common.schema_registry import (
    WIRE_MAGIC_BYTE,
    AsyncSchemaRegistryContractClient,
    SchemaContractError,
    SchemaRegistryContractClient,
    decode_wire_message,
    encode_wire_message,
)
from mlops_common.schemas import DriftAlertEvent, InferenceEvent, RetrainingAuditEvent
from services.drift_worker.baseline_sync import BaselineSyncer
from services.drift_worker.worker import DriftWorker
from services.inference.app.kafka_producer import AsyncTelemetryProducer
from services.retrain_controller.controller import RetrainingController
from services.retrain_controller.policy_guard import PolicyGuard


class _InMemorySchemaRegistryMock:
    """In-memory Confluent Schema Registry REST v1 simulator for httpx.MockTransport."""

    def __init__(self, *, reject_conflict: bool = False) -> None:
        self.next_id = 1
        self.reject_conflict = reject_conflict
        self.compatibility: dict[str, str] = {}
        self.subjects: dict[str, list[tuple[int, str, str]]] = {}
        self.id_to_entry: dict[int, tuple[str, str]] = {}
        self.id_to_bindings: dict[int, list[dict[str, Any]]] = {}
        self.requests: list[tuple[str, str]] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        method = request.method
        self.requests.append((method, path))

        if method == "PUT" and path.startswith("/config/"):
            subject = path.removeprefix("/config/")
            payload = json.loads(request.content.decode("utf-8"))
            self.compatibility[subject] = payload["compatibility"]
            return httpx.Response(200, json={"compatibility": payload["compatibility"]})

        if method == "POST" and path.startswith("/subjects/") and path.endswith("/versions"):
            subject = path.removeprefix("/subjects/").removesuffix("/versions")
            if self.reject_conflict:
                return httpx.Response(
                    409,
                    json={"error_code": 409, "message": "Schema being registered is incompatible"},
                )
            payload = json.loads(request.content.decode("utf-8"))
            schema_type = payload.get("schemaType", "JSON")
            schema_str = payload["schema"]
            existing = self.subjects.get(subject, [])
            for sid, _, existing_str in existing:
                if existing_str == schema_str:
                    return httpx.Response(200, json={"id": sid})

            sid = self.next_id
            self.next_id += 1
            version = len(existing) + 1
            existing.append((sid, schema_type, schema_str))
            self.subjects[subject] = existing
            self.id_to_entry[sid] = (schema_type, schema_str)
            self.id_to_bindings.setdefault(sid, []).append(
                {"subject": subject, "version": version}
            )
            return httpx.Response(200, json={"id": sid})

        if method == "GET" and path.startswith("/schemas/ids/") and path.endswith("/versions"):
            sid = int(path.removeprefix("/schemas/ids/").removesuffix("/versions"))
            bindings = self.id_to_bindings.get(sid)
            if bindings is None:
                return httpx.Response(
                    404,
                    json={"error_code": 40403, "message": "Schema not found"},
                )
            return httpx.Response(200, json=bindings)

        if method == "GET" and path.startswith("/schemas/ids/"):
            sid = int(path.removeprefix("/schemas/ids/"))
            entry = self.id_to_entry.get(sid)
            if entry is None:
                return httpx.Response(
                    404,
                    json={"error_code": 40403, "message": "Schema not found"},
                )
            schema_type, schema_str = entry
            return httpx.Response(200, json={"schemaType": schema_type, "schema": schema_str})

        if method == "POST" and path.startswith("/compatibility/subjects/"):
            subject = path.removeprefix("/compatibility/subjects/").removesuffix(
                "/versions/latest"
            )
            if subject not in self.subjects:
                return httpx.Response(
                    404, json={"error_code": 40401, "message": f"Subject '{subject}' not found"}
                )
            return httpx.Response(200, json={"is_compatible": not self.reject_conflict})

        return httpx.Response(404, json={"message": f"Unhandled route {method} {path}"})


class _StubProducer:
    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []
        self.flushed = False

    def produce(
        self,
        topic: str,
        *,
        key: bytes | None = None,
        value: bytes,
        headers: dict[str, bytes] | None = None,
    ) -> None:
        self.records.append(
            {"topic": topic, "key": key, "value": value, "headers": headers or {}}
        )

    def flush(self, timeout: float = 5.0) -> int:
        self.flushed = True
        return 0


class _StubConsumer:
    def subscribe(self, topics: list[str]) -> None:
        pass

    def close(self) -> None:
        pass


def _sample_inference_event() -> InferenceEvent:
    return InferenceEvent(
        request_id="req-123",
        customer_id="cust_001",
        model_name="credit_risk_scorer",
        model_version="1",
        model_alias="champion",
        features={
            "tx_count_7d": 5,
            "tx_amount_sum_30d": 1200.0,
            "avg_tx_amount_30d": 240.0,
            "credit_utilization_ratio": 0.35,
            "days_since_last_delinquency": 365,
            "debt_to_income_ratio": 0.30,
            "account_tier": "standard",
            "requested_loan_amount": 5000.0,
            "loan_to_avg_tx_ratio": 20.83,
        },
        prediction=0,
        risk_probability=0.18,
        used_fallback_features=False,
        latency_ms=8.4,
    )


def _sample_drift_alert() -> DriftAlertEvent:
    return DriftAlertEvent(
        alert_id="alert-sr-1",
        model_name="credit_risk_scorer",
        champion_version="1",
        window_size=300,
        drifted_features_count=3,
        total_features_count=9,
        drift_share=0.33,
        drifted_columns=["credit_utilization_ratio", "avg_tx_amount_30d"],
        ks_pvalues={"credit_utilization_ratio": 0.001, "avg_tx_amount_30d": 0.004},
        effect_sizes={"credit_utilization_ratio": 0.29, "avg_tx_amount_30d": 0.21},
    )


def test_schema_registry_registration_and_wire_roundtrip() -> None:
    mock_sr = _InMemorySchemaRegistryMock()
    settings = PlatformSettings(schema_registry_strict=True)
    client = SchemaRegistryContractClient(
        settings,
        transport=httpx.MockTransport(mock_sr.handler),
    )
    try:
        registered = client.register_all_contracts()
        assert registered == {
            "ml.inference.events-value": 1,
            "ml.drift.alerts-value": 2,
            "ml.retraining.events-value": 3,
        }
        assert mock_sr.compatibility["ml.inference.events-value"] == "BACKWARD"

        # Verify Draft-07 metadata + title required by Confluent JSON Schema Registry
        stored_schema = json.loads(mock_sr.id_to_entry[1][1])
        assert stored_schema["$schema"] == "http://json-schema.org/draft-07/schema#"
        assert stored_schema["title"] == "InferenceEvent"
        assert "schema_version" in stored_schema["properties"]

        # Cache hit on encode: should not issue additional HTTP requests
        reqs_before = len(mock_sr.requests)
        event = _sample_inference_event()
        wire_bytes = client.encode_event(settings.kafka_topic_inference, event)
        assert len(mock_sr.requests) == reqs_before

        assert wire_bytes[0] == WIRE_MAGIC_BYTE
        schema_id, json_payload = decode_wire_message(wire_bytes)
        assert schema_id == 1
        assert json.loads(json_payload.decode("utf-8"))["customer_id"] == "cust_001"

        decoded = client.decode_event(settings.kafka_topic_inference, wire_bytes, InferenceEvent)
        assert decoded.request_id == event.request_id
        assert decoded.schema_version == "1.0.0"

        # Second decode hits schema cache with zero additional HTTP calls
        reqs_after_first_decode = len(mock_sr.requests)
        _ = client.decode_event(settings.kafka_topic_inference, wire_bytes, InferenceEvent)
        assert len(mock_sr.requests) == reqs_after_first_decode
    finally:
        client.close()


def test_schema_registry_rejects_violations_and_incompatibility() -> None:
    mock_sr = _InMemorySchemaRegistryMock()
    settings = PlatformSettings(schema_registry_strict=True)
    client = SchemaRegistryContractClient(
        settings,
        transport=httpx.MockTransport(mock_sr.handler),
    )
    try:
        registered = client.register_all_contracts()
        inference_id = registered["ml.inference.events-value"]
        drift_id = registered["ml.drift.alerts-value"]

        # 1. Missing 5-byte Confluent wire header under strict mode
        plain_bytes = _sample_inference_event().model_dump_json().encode("utf-8")
        with pytest.raises(SchemaContractError, match="magic byte"):
            client.decode_event(settings.kafka_topic_inference, plain_bytes, InferenceEvent)

        # 2. Unknown schema ID rejected
        unknown_wire = encode_wire_message(999, plain_bytes)
        with pytest.raises(SchemaContractError, match="not registered"):
            client.decode_event(settings.kafka_topic_inference, unknown_wire, InferenceEvent)

        # 3. Cross-topic contract spoofing rejected (drift schema ID sent on inference topic)
        cross_topic_wire = struct.pack(">bI", 0, drift_id) + plain_bytes
        with pytest.raises(SchemaContractError, match=r"title|bound"):
            client.decode_event(settings.kafka_topic_inference, cross_topic_wire, InferenceEvent)

        # 4. Field validation violation rejected even with valid schema ID
        invalid_payload = _sample_inference_event().model_dump(mode="json")
        invalid_payload["risk_probability"] = 3.5
        invalid_wire = encode_wire_message(
            inference_id,
            json.dumps(invalid_payload).encode("utf-8"),
        )
        with pytest.raises(SchemaContractError, match="validation failed"):
            client.decode_event(settings.kafka_topic_inference, invalid_wire, InferenceEvent)
    finally:
        client.close()

    # 5. Incompatible 409 conflict & compatibility endpoint check
    conflict_sr = _InMemorySchemaRegistryMock(reject_conflict=True)
    conflict_client = SchemaRegistryContractClient(
        settings,
        transport=httpx.MockTransport(conflict_sr.handler),
    )
    try:
        with pytest.raises(SchemaContractError, match="Incompatible schema evolution"):
            conflict_client.register_schema("ml.inference.events-value", InferenceEvent)
        # Missing subject returns compatible=True on compatibility endpoint
        assert conflict_client.check_compatibility("ml.inference.events-value", InferenceEvent)
    finally:
        conflict_client.close()

    # 6. Non-strict fallback survives unreachable registry during encode/decode
    def _down(_: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("schema registry unavailable")

    non_strict = PlatformSettings(schema_registry_strict=False)
    resilient_client = SchemaRegistryContractClient(
        non_strict,
        transport=httpx.MockTransport(_down),
    )
    try:
        fallback_bytes = resilient_client.encode_event(
            non_strict.kafka_topic_inference,
            _sample_inference_event(),
        )
        assert fallback_bytes[:1] == b"{"
        decoded = resilient_client.decode_event(
            non_strict.kafka_topic_inference,
            fallback_bytes,
            InferenceEvent,
        )
        assert decoded.customer_id == "cust_001"
    finally:
        resilient_client.close()


async def test_services_schema_registry_end_to_end_wiring(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_sr = _InMemorySchemaRegistryMock()
    settings = PlatformSettings(schema_registry_strict=True)

    async_sr_client = AsyncSchemaRegistryContractClient(
        settings,
        transport=httpx.MockTransport(mock_sr.handler),
    )
    sync_sr_client = SchemaRegistryContractClient(
        settings,
        transport=httpx.MockTransport(mock_sr.handler),
    )

    # 1. Inference AsyncTelemetryProducer serializes with Schema Registry wire header
    telemetry = AsyncTelemetryProducer(settings, schema_client=async_sr_client)
    inf_event = _sample_inference_event()
    inf_wire = await telemetry.serialize_event(inf_event)
    await telemetry.stop()

    assert inf_wire[0] == WIRE_MAGIC_BYTE

    # 2. DriftWorker validates valid wire messages and routes contract violations to DLQ
    drift_producer = _StubProducer()
    worker = DriftWorker(
        settings,
        schema_client=sync_sr_client,
        baseline_syncer=BaselineSyncer(settings, cache_dir=tmp_path / "baseline_cache"),
        consumer=_StubConsumer(),
        producer=drift_producer,
    )
    assert worker.ingest_message_bytes(inf_wire) is True
    assert len(worker._buffer) == 1

    # Poison messages: unframed JSON & unknown schema ID route straight to DLQ
    assert worker.ingest_message_bytes(inf_event.model_dump_json().encode("utf-8")) is False
    assert worker.ingest_message_bytes(encode_wire_message(404, b"{}")) is False
    assert len(drift_producer.records) == 2
    assert all(r["topic"] == settings.kafka_topic_inference_dlq for r in drift_producer.records)
    assert "error" in drift_producer.records[0]["headers"]

    # 3. DriftWorker encodes DriftAlertEvent -> RetrainingController decodes + emits wire AuditEvent
    alert = _sample_drift_alert()
    alert_wire = worker.encode_drift_alert(alert)

    import services.retrain_controller.controller as ctrl_mod

    monkeypatch.setattr(
        ctrl_mod,
        "count_new_labeled_rows",
        lambda _settings, _cutoff: (500, datetime.now(UTC)),
    )
    guard = PolicyGuard(
        state_db_uri=f"sqlite:///{(tmp_path / 'state.db').as_posix()}",
        settings=settings,
    )
    audit_producer = _StubProducer()
    controller = RetrainingController(
        settings,
        schema_client=sync_sr_client,
        guard=guard,
        consumer=_StubConsumer(),
        producer=audit_producer,
    )

    # Corrupt alert wire payload rejected safely without crashing
    assert controller.process_alert_bytes(b"not-wire-framed") is None

    audit = controller.process_alert_bytes(alert_wire)
    assert audit is not None
    assert audit.decision == "SUPPRESSED_PERSISTENCE"
    assert len(audit_producer.records) == 1
    emitted = audit_producer.records[0]
    assert emitted["topic"] == settings.kafka_topic_retrain_events
    decoded_audit: BaseModel = sync_sr_client.decode_event(
        settings.kafka_topic_retrain_events,
        emitted["value"],
        RetrainingAuditEvent,
    )
    assert isinstance(decoded_audit, RetrainingAuditEvent)
    assert decoded_audit.alert_id == alert.alert_id
    sync_sr_client.close()
