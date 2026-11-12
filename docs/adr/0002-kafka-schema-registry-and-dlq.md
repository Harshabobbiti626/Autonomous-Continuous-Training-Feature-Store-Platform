# ADR-0002: Confluent Schema Registry, Wire Contracts, and DLQ Isolation

- **Status**: Accepted
- **Date**: 2026-11-12

## Context

Streaming inference telemetry (`ml.inference.events`), drift alerts (`ml.drift.alerts`), and retraining audit logs (`ml.retraining.events`) cross independent microservice boundaries (`inference-api` -> `drift-worker` -> `retrain-controller`). Without centralized schema governance, breaking payload edits silently corrupt downstream Evidently windows or crash consumer loops with poison pills.

## Decision

1. **Confluent Schema Registry (`cp-schema-registry:7.7.1`) on Kafka KRaft**: Deploy Schema Registry on port `8081` backed by the compacted internal `_schemas` topic (single-broker KRaft compatible, zero Zookeeper required).
2. **Draft-07 JSON Schema Derived from Canonical Pydantic v2 Models**: Export canonical contracts directly from `InferenceEvent`, `DriftAlertEvent`, and `RetrainingAuditEvent` (`src/mlops_common/schemas.py`) under `TopicNameStrategy` subjects (`<topic>-value`) with `BACKWARD` compatibility enforcement.
3. **Confluent 5-Byte Binary Wire Framing**: Frame all outbound Kafka messages as `0x00` magic byte + big-endian uint32 `schema_id` + UTF-8 JSON bytes (`src/mlops_common/schema_registry.py`), caching subject IDs and schema definitions in memory for zero per-message HTTP overhead on the hot path.
4. **Consumer Contract Verification & Dead-Letter Isolation**:
   - Under `SCHEMA_REGISTRY_STRICT=true`, consumers require valid 5-byte Confluent wire headers, verify that the wire `schema_id` belongs to the expected topic subject and record `title`, and validate fields against the Pydantic contract.
   - Violations on `ml.inference.events` never crash `DriftWorker`; malformed or spoofed messages are routed to `ml.inference.events.dlq` with `error` and `source_topic` headers and counted in Prometheus (`drift_worker_dlq_messages_total`, `drift_worker_schema_contract_errors_total`).
   - Invalid alerts in `RetrainingController` increment `retrain_controller_decisions_total{decision="INVALID_CONTRACT"}` and commit offsets safely to prevent poison-pill restart loops.

## Consequences

- **Pros**: Eliminates schema drift between producers and consumers, catches breaking schema evolution at registration time (`409 Conflict` / `--check-only`), prevents cross-topic contract confusion, and isolates malformed payloads without blocking real-time inference or halting drift evaluation.
- **Cons**: Adds one lightweight JVM container (`cp-schema-registry`) to the core Docker Compose stack and requires `--check-only` or contract tests in CI when modifying event fields.

## Alternatives Considered

- **Unframed JSON Strings**: Rejected because Schema Registry compatibility checks cannot be enforced on wire bytes and accidental cross-topic payloads are undetectable until runtime crashes.
- **Apache Avro / Protobuf**: Deferred because all domain feature payloads (`InferenceEvent.features`) use flexible dictionaries aligned with dynamic Feast feature services, whereas JSON Schema validates directly against Pydantic v2 without codegen steps.
