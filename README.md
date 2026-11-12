# Autonomous Continuous Training & Feature Store Platform

An end-to-end, closed-loop MLOps platform unifying **Feast dual-storage feature engineering**, **Kubeflow Pipelines v2 continuous training**, **DVC + MLflow cryptographic lineage**, **Confluent Schema Registry event contracts**, **Evidently AI Kolmogorov-Smirnov drift detection**, and **Prometheus + Grafana observability**.

---

## Key Capabilities

- **Zero Training-Serving Skew (`Feast`)**: Shared SQL Registry (`PostgreSQL`), time-travel Parquet offline store (`MinIO S3` + `PostgreSQL` warehouse mirror), sub-10ms `Redis` online serving, and identical `OnDemandFeatureView` request-time transforms across offline training and live FastAPI scoring.
- **Contract-Governed Streaming (`Kafka KRaft` + `Confluent Schema Registry`)**: Every telemetry, drift-alert, and retraining-audit event is framed with Confluent 5-byte magic headers (`0x00 + uint32 schema_id`) against Draft-07 JSON Schemas (`BACKWARD` compatibility). Corrupt or cross-topic payloads are isolated into `ml.inference.events.dlq`.
- **Anti-Noise Drift Detection (`Evidently AI` + `SciPy`)**: Combines Kolmogorov-Smirnov `p < 0.05` significance with effect-size filtering (`D >= 0.10`) on capped window samples (`<= 1000`) to prevent large-N false alarms.
- **Transactional Policy Guard (`PostgreSQL`)**: Prevents retraining storms using 4 stateful gates: consecutive drift window persistence (`>= 2`), lease-backed single-flight lock, cooldown window, and fresh ground-truth label verification.
- **Reproducible Continuous Training (`KFP v2` + `DVC` + `MLflow`)**: Snapshots point-in-time datasets (`SHA-256` + DVC), enforces chronological splits before fitting scalers/encoders, benchmarks `LogisticRegression` vs. `HistGradientBoostingClassifier` with 95% bootstrap PR-AUC confidence intervals, validates MLflow signatures, and atomically promotes `@challenger -> @champion`.
- **Zero-Downtime Hot-Reload & Rollback**: Inference API swaps promoted `@champion` versions in memory atomically via `/admin/reload`, with one-command rollback via [`scripts/rollback_champion.py`](scripts/rollback_champion.py).

---

## Architecture Overview

```mermaid
flowchart LR
    ETL["Batch / Streaming Features"] -->|"Parquet (s3://feast-offline)"| MinIO["MinIO S3 Storage"]
    MinIO -->|"feast materialize-incremental"| Redis["Redis Online Store (<10ms)"]
    Postgres["PostgreSQL (Feast + MLflow + Policy State)"] -.-> MinIO
    Postgres -.-> Redis

    Client["Client"] -->|"POST /predict"| API["FastAPI Inference (@champion)"]
    Redis -->|"get_online_features()"| API
    API -->|"aiokafka + 5-byte SR frame"| KafkaInf["Apache Kafka (ml.inference.events)"]
    SR["Confluent Schema Registry (BACKWARD JSON)"] -.->|"Register & Verify Schema ID"| KafkaInf
    SR -.->|"Contract Enforcement"| KafkaAlert["Kafka (ml.drift.alerts)"]

    KafkaInf -->|"Manual Offset Commit"| Drift["Evidently Worker (KS + Effect Size)"]
    KafkaInf -.->|"Invalid Contract / Wire Error"| DLQ["Kafka DLQ (ml.inference.events.dlq)"]
    Drift -->|"DriftAlertEvent"| KafkaAlert
    KafkaAlert --> Guard["Retraining Controller + Policy Guard"]

    Guard -->|"kfp.Client / kfp.local"| KFP["Kubeflow Pipelines v2 DAG"]
    MinIO -->|"Point-in-time historical join"| KFP
    KFP <-->|"DVC Snapshot Lineage"| MinIO
    KFP -->|"Metrics + Signature + @challenger"| MLflow["MLflow Model Registry"]
    MLflow -->|"Promote @champion + /admin/reload"| API
```

> Deep-dive walkthrough, closed-loop sequence diagram, and failure-mode analysis live in [`docs/architecture.md`](docs/architecture.md) and our Architecture Decision Records ([`ADR-0001`](docs/adr/0001-dual-storage-and-orchestration.md), [`ADR-0002`](docs/adr/0002-kafka-schema-registry-and-dlq.md)).

---

## Repository Structure

| Path | Responsibility |
| :--- | :--- |
| [`src/mlops_common/`](src/mlops_common) | Typed [`PlatformSettings`](src/mlops_common/config.py), Pydantic event contracts ([`schemas.py`](src/mlops_common/schemas.py)), [`schema_registry.py`](src/mlops_common/schema_registry.py) codec & REST client, [`S3StorageClient`](src/mlops_common/storage.py), Feast factory, and MLflow utilities |
| [`feature_repo/`](feature_repo) | Feast Entities, `FileSource`, `FeatureView`, `OnDemandFeatureView` (`loan_to_avg_tx_ratio`), and `FeatureService` (`credit_risk_v1`) |
| [`services/inference/`](services/inference) | FastAPI online scorer (`/predict`, `/health`, `/ready`, `/admin/reload`, `/metrics`), Redis Feast client, atomic `@champion` model holder, and async Kafka producer |
| [`services/drift_worker/`](services/drift_worker) | Kafka consumer with Schema Registry validation, DLQ isolation, active baseline S3 sync, and Evidently KS + effect-size evaluator |
| [`services/retrain_controller/`](services/retrain_controller) | Drift-alert consumer, PostgreSQL Policy Guard state machine, and KFP v2 / hot-reload dispatcher |
| [`pipelines/`](pipelines) | KFP v2 DAG ([`retraining_pipeline.py`](pipelines/retraining_pipeline.py)), compiled IR YAML, dual-profile [`runner.py`](pipelines/runner.py), and modular stage logic (`snapshot`, `preprocess`, `train`, `evaluate`) |
| [`data_sim/`](data_sim) | Synthetic credit-risk data generator (`baseline` & covariate-`shifted`), HTTP traffic generator, and closed-loop E2E verifier |
| [`infra/`](infra) | Postgres multi-DB bootstrap SQL, Prometheus scrape config, and pre-provisioned Grafana dashboard ([`mlops-platform.json`](infra/grafana/dashboards/mlops-platform.json)) |
| [`k8s/`](k8s) | Kubernetes Deployment/ConfigMap/Secret manifests and KinD + KFP Standalone setup guide |
| [`scripts/`](scripts) | One-step Windows (`bootstrap.ps1`), Linux/macOS (`bootstrap.sh`), and champion rollback scripts |
| [`tests/`](tests) | Unit & E2E integration suites covering Feast anti-leakage parity, Evidently drift separation, Policy Guard transitions, KFP compilation, FastAPI serving, and Schema Registry contracts |

---

## Quick Start in 3 Commands

> **Prerequisites**: [Docker Desktop](https://www.docker.com/products/docker-desktop/) (`8-10 GB` RAM allocated in WSL 2) or [GitHub Codespaces](.devcontainer/devcontainer.json), plus [`uv`](https://docs.astral.sh/uv/).

### 1. Bootstrap Infra, Schema Contracts, Feast & Initial `@champion` v1

**Windows PowerShell:**

```powershell
.\scripts\bootstrap.ps1
```

**Linux / macOS:**

```bash
chmod +x scripts/bootstrap.sh && ./scripts/bootstrap.sh
```

### 2. Start Inference, Drift Worker, Retraining Controller & Observability

```bash
docker compose --profile app up -d
docker compose -f docker-compose.yml -f docker-compose.observability.yml --profile app up -d
```

### 3. Verify Closed-Loop Drift Detection & Autonomous Retraining

```bash
uv run python -m data_sim.verify_closed_loop
```

This simulates normal and covariate-shifted traffic, verifies Kolmogorov-Smirnov drift alerts in Evidently AI, passes the PostgreSQL Policy Guard, executes the KFP v2 + DVC + MLflow pipeline, promotes `@champion` v2, and confirms FastAPI hot-reloads with zero downtime.

---

## Service Endpoints & Event Contracts

| Service | URL | Purpose |
| :--- | :--- | :--- |
| FastAPI Inference API | `http://localhost:8000/docs` | Real-time scoring (`/predict`), `/health`, `/ready`, `/metrics`, `/admin/reload` |
| Kafka Schema Registry | `http://localhost:8081/subjects` | Confluent JSON Schema contracts & `BACKWARD` compatibility governance |
| MLflow Model Registry | `http://localhost:5000` | Experiment metrics, DVC hashes, signatures, `@champion`/`@challenger` aliases |
| MinIO S3 Console | `http://localhost:9001` | Buckets (`feast-offline`, `dvc-storage`, `mlflow-artifacts`, `drift-reports`) |
| Evidently Worker Metrics | `http://localhost:8001/metrics` | Per-feature KS p-values, KS statistics, drifted feature share, DLQ metrics |
| Retrain Controller Metrics | `http://localhost:8002/metrics` | Policy Guard decision counters |
| Grafana | `http://localhost:3000` | Pre-provisioned MLOps dashboard (`admin` / `admin`) |
| Prometheus | `http://localhost:9090` | Metric scraping & query console |

### Kafka Topic Contracts (`BACKWARD` Compatibility)

| Topic | Schema Registry Subject | Payload Model | Failure / Poison-Pill Handling |
| :--- | :--- | :--- | :--- |
| `ml.inference.events` | `ml.inference.events-value` | `InferenceEvent` (`1.0.0`) | Routed to `ml.inference.events.dlq` with error headers |
| `ml.drift.alerts` | `ml.drift.alerts-value` | `DriftAlertEvent` (`1.0.0`) | Rejected (`INVALID_CONTRACT`), logged, and offset committed |
| `ml.retraining.events` | `ml.retraining.events-value` | `RetrainingAuditEvent` (`1.0.0`) | Enforced by strict producer contract encoding |

---

## Execution Profiles (16 GB Laptop vs. Full Kubernetes)

- **Profile A (`EXECUTION_PROFILE=local_runner`)**: Runs Docker Compose infrastructure (`Postgres`, `Redis`, `MinIO`, `Kafka KRaft`, `Confluent Schema Registry`, `MLflow`) + compiled KFP v2 pipelines via `kfp.local` (`~5-7 GB` total RAM). Ideal for `16 GB` workstations or **GitHub Codespaces** ([`.devcontainer/devcontainer.json`](.devcontainer/devcontainer.json)).
- **Profile B (`EXECUTION_PROFILE=kfp_cluster`)**: Deploys KFP v2 Standalone + platform microservices on KinD or cloud Kubernetes ([`k8s/kfp-standalone/README.md`](k8s/kfp-standalone/README.md)) and triggers runs remotely via `kfp.Client`.

---

## Running Quality Checks & Tests (No Docker Required)

```bash
uv sync --python 3.12
uv run ruff check .
uv run mypy src pipelines services data_sim
uv run python -m pipelines.runner --compile-only
uv run pytest -vv
```

To verify or register Schema Registry compatibility against a live Schema Registry instance:

```bash
uv run python -m mlops_common.schema_registry --check-only
```

---

## Key Environment Variables

See [`.env.example`](.env.example) for the complete inventory:

| Variable | Example Default | Description |
| :--- | :--- | :--- |
| `EXECUTION_PROFILE` | `local_runner` | `local_runner` (KFP local) or `kfp_cluster` (remote KFP API) |
| `POSTGRES_HOST` | `localhost` | Postgres host (`postgres` inside Docker network) |
| `REDIS_HOST` | `localhost` | Feast online store Redis host |
| `MINIO_ENDPOINT_URL` | `http://localhost:9000` | S3-compatible endpoint for Parquet, DVC, MLflow & Evidently reports |
| `KAFKA_BOOTSTRAP_SERVERS` | `localhost:9092` | Kafka KRaft bootstrap servers (`kafka:29092` inside Docker) |
| `SCHEMA_REGISTRY_URL` | `http://localhost:8081` | Confluent Schema Registry endpoint (`schema-registry:8081` in Docker) |
| `SCHEMA_REGISTRY_STRICT` | `true` | Enforce 5-byte Confluent wire framing and contract ownership checks |
| `DRIFT_KS_PVALUE_THRESHOLD` | `0.05` | Kolmogorov-Smirnov significance p-value threshold |
| `DRIFT_EFFECT_SIZE_THRESHOLD` | `0.10` | Minimum KS D-statistic effect size preventing large-N false positives |
| `RETRAIN_CONSECUTIVE_WINDOWS` | `2` | Consecutive drifted windows required before triggering retraining |
| `RETRAIN_COOLDOWN_SECONDS` | `300` | Cooldown window between automated retraining triggers |
| `RETRAIN_MIN_NEW_LABELED_ROWS` | `200` | Minimum fresh labeled records required in offline store before retraining |

---

## Instant Model Rollback

```bash
uv run python scripts/rollback_champion.py
```

---

## Documentation & ADRs

- [System Architecture & Sequence Walkthrough](docs/architecture.md)
- [ADR-0001: Dual-Storage Feature Store & Dual-Profile KFP v2 Execution](docs/adr/0001-dual-storage-and-orchestration.md)
- [ADR-0002: Confluent Schema Registry, Wire Contracts, and DLQ Isolation](docs/adr/0002-kafka-schema-registry-and-dlq.md)
- [Kubernetes & KFP Standalone Deployment Guide](k8s/kfp-standalone/README.md)

---

## Troubleshooting Playbook (Top 5 Issues)

1. **Docker Desktop / WSL 2 OOM when running Kubernetes KFP Standalone (`16 GB` host)**:
   - Use Profile A (`EXECUTION_PROFILE=local_runner`) instead of running KinD + KFP Standalone alongside Kafka/MLflow on a 16 GB machine.
2. **MLflow `cloudpickle` Deserialization Error (`TypeError: code() argument 13...`)**:
   - Always keep Python pinned to `3.12` across local `.venv` (`.python-version`) and Docker images (`docker/platform.Dockerfile`).
3. **Kafka Connection Refused from Host vs. Container**:
   - Kafka advertises dual listeners: `localhost:9092` for host Python scripts and `kafka:29092` for Docker containers. Ensure `KAFKA_BOOTSTRAP_SERVERS` matches where the process runs.
4. **Retraining Controller Logs `ABORTED_LABEL_STARVATION`**:
   - The Policy Guard detected covariate drift, but fewer than `RETRAIN_MIN_NEW_LABELED_ROWS` new ground-truth labels exist in the offline store since the last run. Seed or ingest new labeled rows (`python -m data_sim.generate_historical --mode shifted --append`).
5. **FastAPI Returns `used_fallback_features: true`**:
   - The requested `customer_id` has not been materialized into Redis yet (or TTL expired). Run `feast materialize-incremental` inside `feature_repo/` or push online features.
