# Autonomous Continuous Training & Feature Store Platform

**Self-healing production MLOps platform** that detects real-world data drift on live predictions, prevents false-positive retraining storms, trains and validates candidate models with cryptographic data lineage, and hot-swaps promoted models with zero API downtime.

> **Built for real-time credit-risk scoring** — uniting **Feast** (PostgreSQL SQL Registry + MinIO Parquet + Redis), **FastAPI**, **Apache Kafka KRaft + Confluent Schema Registry**, **Evidently AI**, **Kubeflow Pipelines v2**, **DVC**, **MLflow**, **Prometheus**, and **Grafana**.

---

## Why This Platform Exists (The Problems It Solves)

Most ML systems break in production not because of the model architecture, but because of operational gaps between training and serving:

| Production Failure Mode                   | What Usually Goes Wrong                                                                                                                       | How This Platform Solves It                                                                                                                                                                                                                                                                                                      |
| :---------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **1. Training-Serving Skew**              | Feature formulas written in Pandas/SQL during training diverge from API code in production, silently corrupting predictions.                  | **Feast Single Definition (`credit_risk_v1`)**: `OnDemandFeatureView` (`loan_to_avg_tx_ratio`) and entity joins run identically for offline training (`MinIO Parquet`) and online serving (`Redis < 10ms`).                                                                                                                      |
| **2. Future Data Leakage**                | Random row splits or naive joins leak post-outcome features into training sets, inflating offline accuracy that collapses live.               | **Point-in-Time Joins + Chronological Splits**: Feast enforces `feature_timestamp <= event_timestamp`, and [`preprocess.py`](pipelines/logic/preprocess.py) splits strictly by time before fitting scalers/encoders.                                                                                                             |
| **3. Noisy Alerts & Retraining Storms**   | Standard p-value drift tests trigger on large samples (`N > 500`) from tiny statistical noise, causing runaway compute bills and oscillation. | **Dual-Gate KS + Transactional Policy Guard**: Pairs Evidently KS (`p < 0.05`) with effect-size filtering (`D >= 0.10`), then requires `>= 2` consecutive windows, a PostgreSQL `FOR UPDATE` single-flight lock, cooldown timers, and fresh ground-truth labels.                                                                 |
| **4. Silent Schema Drift & Poison Pills** | Unvalidated producer JSON changes crash downstream consumers or silently distort drift windows.                                               | **Confluent Schema Registry + DLQ**: Frame events with Confluent 5-byte magic headers (`0x00 + schema_id`) under `BACKWARD` compatibility; invalid or cross-topic messages route to `ml.inference.events.dlq`.                                                                                                                   |
| **5. Cascading Infra Outages**            | If Redis stalls or an MLflow artifact download fails, scoring endpoints return HTTP `500` or drop loaded models.                              | **Circuit Breakers & Graceful Degradation**: [`CircuitBreaker`](src/mlops_common/resilience.py) degrades Redis misses/outages cleanly to `DEFAULT_FEATURE_FALLBACKS`, [`AtomicModelHolder`](services/inference/app/model_loader.py) retains the live `@champion` on failed reloads, and Kafka runs behind a bounded async queue. |
| **6. Risky Blind Deployments**            | Overwriting production models without holdout parity checks or fast rollback causes silent revenue loss.                                      | **Champion/Challenger Gate & Instant Rollback**: Requires matching MLflow signatures + holdout PR-AUC + calibration (`brier_score`) tracking before shifting `@champion`, hot-reloading via authenticated `POST /admin/reload`, and supporting 1-command rollback.                                                               |

---

## Domain Use Case: Real-Time Credit-Risk Scoring

To demonstrate every production guarantee concretely, the platform serves an end-to-end **credit default risk classifier** (`credit_risk_scorer`):

1. **Online Request**: A client sends `{"customer_id": "cust_001", "requested_loan_amount": 5000.0}` to `POST /predict`.
2. **Real-Time Feature Hydration (`<10ms`)**: FastAPI fetches historical customer behavior from **Redis** (`tx_count_7d`, `tx_amount_sum_30d`, `avg_tx_amount_30d`, `credit_utilization_ratio`, `days_since_last_delinquency`, `debt_to_income_ratio`, `account_tier`) and computes the request-time feature `loan_to_avg_tx_ratio` via Feast. Cold-start/unseen customers deterministically receive `DEFAULT_FEATURE_FALLBACKS` (`used_fallback_features: true`).
3. **Prediction & Non-Blocking Telemetry**: The in-memory MLflow `@champion` model (`LogisticRegression` or `HistGradientBoostingClassifier`) returns `prediction` (`0`/`1`) and `risk_probability`, while pushing an `InferenceEvent` onto an async queue so Kafka/Schema Registry overhead never slows down the HTTP response.

---

## How the Autonomous Closed Loop Works

1. **Serve & Stream**: FastAPI scores requests with `@champion` v1 and asynchronously emits Confluent wire-framed `InferenceEvent` records to Kafka (`ml.inference.events`).
2. **Detect Drift**: [`DriftWorker`](services/drift_worker/worker.py) consumes windows of live traffic (routing malformed/spoofed wire payloads to `ml.inference.events.dlq`), syncs the active `@champion` reference baseline from MinIO, and runs Evidently AI Kolmogorov-Smirnov (`p < 0.05` and `D >= 0.10`) evaluations. When `>= 30%` of features drift, it emits a `DriftAlertEvent` (`ml.drift.alerts`) and archives HTML/JSON Evidently reports to S3.
3. **Evaluate Policy Guard**: [`RetrainingController`](services/retrain_controller/controller.py) validates the alert through [`PolicyGuard`](services/retrain_controller/policy_guard.py) in PostgreSQL (`mlops_state`):
   - Is another retraining run holding the single-flight lease lock? -> `SUPPRESSED_IN_FLIGHT`
   - Is the cooldown timer active? -> `SUPPRESSED_COOLDOWN`
   - Have `< 2` consecutive windows drifted? -> `SUPPRESSED_PERSISTENCE`
   - Have `< 200` new ground-truth labeled records arrived in offline storage? -> `ABORTED_LABEL_STARVATION`
4. **Train & Gate (`KFP v2` + `DVC` + `MLflow`)**: Only when all four gates pass does the platform trigger the 4-stage Kubeflow Pipelines v2 DAG (`extract_snapshot_op` -> `validate_and_split_op` -> `train_model_op` -> `evaluate_and_promote_op`), logging `SHA-256` data hashes, 95% bootstrap PR-AUC intervals, Brier calibration scores, and MLflow signatures.
5. **Promote & Hot-Reload**: If `@challenger` matches the input schema and beats `@champion` on holdout PR-AUC within regression tolerance, MLflow shifts `@champion` atomically, records `previous_champion_version`, updates MinIO's drift baseline, and notifies FastAPI via authenticated `POST /admin/reload` with exponential backoff retries.

```mermaid
flowchart LR
    ETL["Batch / Streaming Features"] -->|"Parquet (s3://feast-offline)"| MinIO["MinIO S3 Storage"]
    MinIO -->|"feast materialize-incremental"| Redis["Redis Online Store (<10ms)"]
    Postgres["PostgreSQL (Feast + MLflow + Policy State)"] -.-> MinIO
    Postgres -.-> Redis

    Client["Client"] -->|"POST /predict (Bearer + X-Request-ID)"| API["FastAPI Inference (@champion)"]
    Redis -->|"Circuit-Protected Online Lookup"| API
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
    MLflow -->|"Promote @champion + Retry /admin/reload"| API
```

> Full sequence diagrams, contract specs, and failure-mode matrices live in [`docs/architecture.md`](docs/architecture.md), [`ADR-0001`](docs/adr/0001-dual-storage-and-orchestration.md), and [`ADR-0002`](docs/adr/0002-kafka-schema-registry-and-dlq.md).

---

## Production Security, Resilience & Infrastructure Highlights

- **Resilience & Fault Tolerance** ([`resilience.py`](src/mlops_common/resilience.py)): Bounded exponential backoff with jitter (`retry_with_backoff`) across S3 (`botocore` standard retries), MLflow model loading, and `/admin/reload` webhook notifications; `CircuitBreaker` on Feast Redis lookups.
- **API Hardening** ([`main.py`](services/inference/app/main.py)): Constant-time `hmac.compare_digest` Bearer authentication on `/admin/reload` (`API_ADMIN_TOKEN`) and `/predict` (`API_INFERENCE_TOKEN`), `X-Request-ID` & W3C `traceparent` log correlation, `X-Process-Time-Ms` headers, and structured **RFC 7807 `application/problem+json`** errors.
- **Kubernetes & Container Hardening** ([`deployments.yaml`](k8s/platform/deployments.yaml), [`docker-compose.yml`](docker-compose.yml)): Non-root UID `10001`, `seccompProfile: RuntimeDefault`, `allowPrivilegeEscalation: false`, `capabilities.drop: ["ALL"]`, `startupProbe`/`readinessProbe`/`livenessProbe`, `PodDisruptionBudget`, and `HorizontalPodAutoscaler` (`2..6` replicas).
- **CI/CD Quality Gates** ([`ci.yml`](.github/workflows/ci.yml)): Automated `ruff`, `mypy`, KFP v2 IR YAML compilation, Docker/K8s YAML schema validation, and `pytest --cov-fail-under=75`.

---

## Repository Structure

| Path                                                          | Responsibility                                                                                                                                                                                                                                                                                                                                                       |
| :------------------------------------------------------------ | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [`src/mlops_common/`](src/mlops_common)                       | Typed [`PlatformSettings`](src/mlops_common/config.py), Pydantic contracts ([`schemas.py`](src/mlops_common/schemas.py)), [`schema_registry.py`](src/mlops_common/schema_registry.py) codec/client, [`resilience.py`](src/mlops_common/resilience.py) (`CircuitBreaker` & backoff), [`storage.py`](src/mlops_common/storage.py), Feast factory, and MLflow utilities |
| [`feature_repo/`](feature_repo)                               | Feast Entities, `FileSource`, `FeatureView`, `OnDemandFeatureView` (`loan_to_avg_tx_ratio`), and `FeatureService` (`credit_risk_v1`)                                                                                                                                                                                                                                 |
| [`services/inference/`](services/inference)                   | FastAPI scorer (`/predict`, `/health`, `/ready`, `/admin/reload`, `/metrics`), circuit-protected Feast client, atomic `@champion` model holder, and async Kafka producer                                                                                                                                                                                             |
| [`services/drift_worker/`](services/drift_worker)             | Kafka consumer with Schema Registry validation, DLQ isolation, S3 baseline sync, and Evidently KS + effect-size detector                                                                                                                                                                                                                                             |
| [`services/retrain_controller/`](services/retrain_controller) | Drift-alert consumer, PostgreSQL Policy Guard state machine (`FOR UPDATE` locking), and KFP v2 / hot-reload dispatcher                                                                                                                                                                                                                                               |
| [`pipelines/`](pipelines)                                     | KFP v2 DAG ([`retraining_pipeline.py`](pipelines/retraining_pipeline.py)), compiled IR YAML, dual-profile [`runner.py`](pipelines/runner.py), and stage logic (`snapshot`, `preprocess`, `train`, `evaluate`)                                                                                                                                                        |
| [`data_sim/`](data_sim)                                       | Synthetic credit-risk dataset generator (`baseline` & covariate-`shifted`), HTTP load generator, and closed-loop E2E verifier                                                                                                                                                                                                                                        |
| [`infra/`](infra)                                             | PostgreSQL multi-DB bootstrap SQL, Prometheus scrape config, and pre-provisioned Grafana dashboard ([`mlops-platform.json`](infra/grafana/dashboards/mlops-platform.json))                                                                                                                                                                                           |
| [`k8s/`](k8s)                                                 | Hardened Kubernetes Deployments, Services, HPA, PDB, Secrets/ConfigMap, and KinD + KFP Standalone guide                                                                                                                                                                                                                                                              |
| [`scripts/`](scripts)                                         | One-step Windows (`bootstrap.ps1`), Linux/macOS (`bootstrap.sh`), and champion rollback scripts                                                                                                                                                                                                                                                                      |
| [`tests/`](tests)                                             | Unit & E2E integration suites covering Feast parity, Evidently drift, Policy Guard transitions, KFP compilation, Schema Registry contracts, RFC 7807 errors, Bearer auth, and Circuit Breaker recovery                                                                                                                                                               |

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

---

## Service Endpoints & Event Contracts

| Service                    | URL                              | Purpose                                                                          |
| :------------------------- | :------------------------------- | :------------------------------------------------------------------------------- |
| FastAPI Inference API      | `http://localhost:8000/docs`     | Real-time scoring (`/predict`), `/health`, `/ready`, `/metrics`, `/admin/reload` |
| Kafka Schema Registry      | `http://localhost:8081/subjects` | Confluent JSON Schema contracts & `BACKWARD` compatibility governance            |
| MLflow Model Registry      | `http://localhost:5000`          | Experiment metrics, DVC hashes, signatures, `@champion`/`@challenger` aliases    |
| MinIO S3 Console           | `http://localhost:9001`          | Buckets (`feast-offline`, `dvc-storage`, `mlflow-artifacts`, `drift-reports`)    |
| Evidently Worker Metrics   | `http://localhost:8001/metrics`  | Per-feature KS p-values, KS statistics, drifted feature share, DLQ metrics       |
| Retrain Controller Metrics | `http://localhost:8002/metrics`  | Policy Guard decision counters                                                   |
| Grafana                    | `http://localhost:3000`          | Pre-provisioned MLOps dashboard (`admin` / `admin`)                              |
| Prometheus                 | `http://localhost:9090`          | Metric scraping & query console                                                  |

### Kafka Topic Contracts (`BACKWARD` Compatibility)

| Topic                  | Schema Registry Subject      | Payload Model                    | Failure / Poison-Pill Handling                              |
| :--------------------- | :--------------------------- | :------------------------------- | :---------------------------------------------------------- |
| `ml.inference.events`  | `ml.inference.events-value`  | `InferenceEvent` (`1.0.0`)       | Routed to `ml.inference.events.dlq` with error headers      |
| `ml.drift.alerts`      | `ml.drift.alerts-value`      | `DriftAlertEvent` (`1.0.0`)      | Rejected (`INVALID_CONTRACT`), logged, and offset committed |
| `ml.retraining.events` | `ml.retraining.events-value` | `RetrainingAuditEvent` (`1.0.0`) | Enforced by strict producer contract encoding               |

---

## Execution Profiles (16 GB Laptop vs. Full Kubernetes)

- **Profile A (`EXECUTION_PROFILE=local_runner`)**: Runs Docker Compose infrastructure (`Postgres`, `Redis`, `MinIO`, `Kafka KRaft`, `Confluent Schema Registry`, `MLflow`) + compiled KFP v2 pipelines via `kfp.local` (`~5-7 GB` total RAM). Ideal for `16 GB` workstations or **GitHub Codespaces** ([`.devcontainer/devcontainer.json`](.devcontainer/devcontainer.json)).
- **Profile B (`EXECUTION_PROFILE=kfp_cluster`)**: Deploys KFP v2 Standalone + hardened platform microservices on KinD or cloud Kubernetes ([`k8s/kfp-standalone/README.md`](k8s/kfp-standalone/README.md)) and triggers runs remotely via `kfp.Client`.

---

## Running Quality Checks & Tests (No Docker Required)

```bash
uv sync --python 3.12
uv run ruff check .
uv run mypy src pipelines services data_sim
uv run python -m pipelines.runner --compile-only
uv run pytest --cov=src --cov=pipelines --cov=services --cov-report=term-missing --cov-fail-under=75 -vv
```

To verify or register Schema Registry compatibility against a live Schema Registry instance:

```bash
uv run python -m mlops_common.schema_registry --check-only
```

---

## Key Environment Variables

See [`.env.example`](.env.example) for the complete inventory:

| Variable                          | Example Default         | Description                                                               |
| :-------------------------------- | :---------------------- | :------------------------------------------------------------------------ |
| `EXECUTION_PROFILE`               | `local_runner`          | `local_runner` (KFP local) or `kfp_cluster` (remote KFP API)              |
| `POSTGRES_HOST`                   | `localhost`             | Postgres host (`postgres` inside Docker network)                          |
| `REDIS_HOST`                      | `localhost`             | Feast online store Redis host                                             |
| `MINIO_ENDPOINT_URL`              | `http://localhost:9000` | S3-compatible endpoint for Parquet, DVC, MLflow & Evidently reports       |
| `KAFKA_BOOTSTRAP_SERVERS`         | `localhost:9092`        | Kafka KRaft bootstrap servers (`kafka:29092` inside Docker)               |
| `SCHEMA_REGISTRY_URL`             | `http://localhost:8081` | Confluent Schema Registry endpoint (`schema-registry:8081` in Docker)     |
| `SCHEMA_REGISTRY_STRICT`          | `true`                  | Enforce 5-byte Confluent wire framing and contract ownership checks       |
| `API_ADMIN_TOKEN`                 | `""`                    | Optional Bearer token guarding `POST /admin/reload`                       |
| `API_INFERENCE_TOKEN`             | `""`                    | Optional Bearer token guarding `POST /predict`                            |
| `REDIS_CIRCUIT_BREAKER_THRESHOLD` | `5`                     | Consecutive Feast Redis errors before opening the circuit breaker         |
| `DRIFT_KS_PVALUE_THRESHOLD`       | `0.05`                  | Kolmogorov-Smirnov significance p-value threshold                         |
| `DRIFT_EFFECT_SIZE_THRESHOLD`     | `0.10`                  | Minimum KS D-statistic effect size preventing large-N false positives     |
| `RETRAIN_CONSECUTIVE_WINDOWS`     | `2`                     | Consecutive drifted windows required before triggering retraining         |
| `RETRAIN_COOLDOWN_SECONDS`        | `300`                   | Cooldown window between automated retraining triggers                     |
| `RETRAIN_MIN_NEW_LABELED_ROWS`    | `200`                   | Minimum fresh labeled records required in offline store before retraining |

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
   - The requested `customer_id` has not been materialized into Redis yet (or the Redis circuit breaker degraded gracefully during a Redis outage). Run `feast materialize-incremental` inside `feature_repo/` and check `GET /ready` (`feast_circuit_state`).
