# System Architecture & Operational Design

## 1. Dual-Storage Feature Platform (Feast)

- **SQL Registry (`PostgreSQL`)**: Stores `Entity`, `FeatureView`, `OnDemandFeatureView`, and `FeatureService` metadata (`feast_registry` DB) safely across concurrent services and pipeline steps.
- **Offline Store (`Parquet on MinIO` + `Postgres Warehouse Mirror`)**: Historical batch features are stored as timestamped Parquet partitions (`s3://feast-offline/features/customer_risk_features.parquet`), with optional mirror writes into `offline_warehouse.customer_risk_features`. Point-in-time joins (`get_historical_features`) enforce `feature_timestamp <= entity_event_timestamp`.
- **Online Store (`Redis`)**: Materialized latest values per `customer_id` served via single-roundtrip Redis lookups (`get_online_features`), with deterministic fallback imputation (`DEFAULT_FEATURE_FALLBACKS`) when an unseen customer arrives.
- **Zero Training-Serving Skew**: `customer_loan_ratio_odfv` computes `loan_to_avg_tx_ratio` identically during historical training extraction and online FastAPI inference.

---

## 2. Continuous Training & Lineage (KFP v2 + DVC + MLflow)

The KFP v2 DAG (`pipelines/retraining_pipeline.py`) compiles to portable IR YAML (`pipelines/retraining_pipeline.yaml`) and executes four stages (`local_runner` via `kfp.local` or `kfp_cluster` via `kfp.Client`):

1. `extract_snapshot_op`: Runs Feast point-in-time historical join and versions the exact snapshot via SHA-256 + DVC/S3 (`s3://dvc-storage/snapshots/<sha256>/`).
2. `validate_and_split_op`: Validates schema & null frequencies, sorts chronologically, and produces strict `train` / `val` / `test` splits plus `reference_features.parquet` before any scaler/encoder is fit.
3. `train_model_op`: Evaluates multiple candidate classifiers (`LogisticRegression` baseline vs. `HistGradientBoostingClassifier`), computes 95% bootstrap PR-AUC confidence intervals and per-tier slices, logs lineage tags (`dvc.data_hash`, `feast.feature_service`, `kfp.run_id`) + MLflow model signature, and tags the version `@challenger`.
4. `evaluate_and_promote_op`: Asserts signature compatibility against `@champion`, benchmarks both models on the holdout test split, shifts `@champion` atomically if the challenger clears thresholds, records `previous_champion_version` for rollback, and publishes the updated `champion_reference.parquet` baseline to MinIO for Evidently.

---

## 3. Closed-Loop Streaming Flow & Retraining Policy Guard

```mermaid
sequenceDiagram
    autonumber
    participant Client
    participant API as FastAPI Inference
    participant Redis as Redis Online Store
    participant SR as Schema Registry
    participant Kafka as Kafka KRaft
    participant Drift as Evidently Worker
    participant Guard as Retrain Controller + Postgres
    participant KFP as KFP v2 + MLflow

    Client->>API: POST /predict
    API->>Redis: get_online_features()
    Redis-->>API: Feature vector (or fallback defaults)
    API-->>Client: 200 PredictionResponse
    API->>SR: Lookup / cache ml.inference.events-value schema ID
    API->>Kafka: Produce 5-byte wire frame -> ml.inference.events
    Kafka->>Drift: Poll batch (manual offset commit)
    Drift->>SR: Verify wire schema ID + ownership
    Drift->>Drift: Evidently KS p < 0.05 + D >= 0.10
    alt Drift breached
        Drift->>Kafka: Wire-framed DriftAlertEvent -> ml.drift.alerts
        Kafka->>Guard: Consume alert
        Guard->>Guard: Check persistence, lock, cooldown & label freshness
        Guard->>KFP: Trigger KFP v2 DAG & promote @champion v2
        Guard->>API: POST /admin/reload (atomic model swap)
        Guard->>Kafka: Emit RetrainingAuditEvent -> ml.retraining.events
    end
```

### Policy Guard State Machine (`services/retrain_controller/policy_guard.py`)
Persists transactional run state in PostgreSQL (`mlops_state`) and enforces four operational gates:
- **Persistence**: Requires `>= 2` consecutive drifted windows before triggering compute.
- **Single-Flight Lock**: Lease-backed lock prevents concurrent duplicate retraining jobs.
- **Cooldown Window**: Enforces a minimum recovery window between completed triggers.
- **Label Freshness**: Verifies `RETRAIN_MIN_NEW_LABELED_ROWS` new ground-truth labels exist in PostgreSQL (`offline_warehouse`) before launching training.

---

## 4. Event Contracts, Schema Registry & Dead-Letter Queue

All inter-service Kafka events use Confluent Schema Registry (`confluentinc/cp-schema-registry:7.7.1`) with Draft-07 JSON Schemas exported from `src/mlops_common/schemas.py`:

| Topic | Subject (`TopicNameStrategy`) | Contract Model | Compatibility | On Violation |
| :--- | :--- | :--- | :--- | :--- |
| `ml.inference.events` | `ml.inference.events-value` | `InferenceEvent` | `BACKWARD` | Routed to `ml.inference.events.dlq` with `error` & `source_topic` headers |
| `ml.drift.alerts` | `ml.drift.alerts-value` | `DriftAlertEvent` | `BACKWARD` | Rejected & logged (`INVALID_CONTRACT`), offset committed cleanly |
| `ml.retraining.events` | `ml.retraining.events-value` | `RetrainingAuditEvent` | `BACKWARD` | Producer raises `SchemaContractError` under strict mode |

Wire framing follows the Confluent 5-byte header specification (`0x00` magic byte + big-endian `uint32` `schema_id` + UTF-8 JSON). Setting `SCHEMA_REGISTRY_STRICT=false` allows non-strict plain JSON fallback only during temporary registry network outages while still enforcing full Pydantic v2 validation.

---

## 5. Observability (Prometheus & Grafana)

- **Inference API (`:8000/metrics`)**: Request throughput/status, end-to-end inference latency histograms, Feast Redis latency & fallback counters, active model version gauge, and async Kafka emission statuses (`sent`, `dropped_queue_full`, `schema_error`, `error`).
- **Evidently Drift Worker (`:8001/metrics`)**: Evaluated windows, drifted feature share gauge, per-feature KS p-values and D-statistics, DLQ message totals, and contract violation counters.
- **Retraining Controller (`:8002/metrics`)**: Policy decision counters (`TRIGGERED`, `SUPPRESSED_PERSISTENCE`, `SUPPRESSED_IN_FLIGHT`, `SUPPRESSED_COOLDOWN`, `ABORTED_LABEL_STARVATION`, `COMPLETED_PROMOTED`, `INVALID_CONTRACT`, `FAILED`).
- **Grafana (`:3000`)**: Auto-provisions Prometheus datasource and pre-built platform dashboard from `infra/grafana/dashboards/mlops-platform.json`.

---

## 6. Failure Modes & Graceful Degradation

| Component Outage | Guardrail Behavior |
| :--- | :--- |
| **Redis online feature miss / stale customer** | Imputes deterministic `DEFAULT_FEATURE_FALLBACKS`, marks `used_fallback_features=true`, increments `feast_online_fallback_total`. |
| **Kafka broker saturation / outage** | Inference bounded `asyncio.Queue` drops excess telemetry without blocking `/predict`; circuit breaker retries async connection. |
| **Malformed payload / schema spoofing** | Drift worker routes invalid bytes to `ml.inference.events.dlq`; controller skips poison pills cleanly without restart loops. |
| **New `@challenger` fails quality or signature gate** | Promotion blocked cleanly in `evaluate.py`; active `@champion` continues serving traffic untouched. |
