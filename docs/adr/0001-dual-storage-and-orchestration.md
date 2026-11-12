# ADR-0001: Dual-Storage Feature Store & Dual-Profile KFP v2 Execution

- **Status**: Accepted
- **Date**: 2026-11-11

## Context
The platform requires Feast dual storage (Redis online + Parquet/PostgreSQL offline), Kubeflow Pipelines v2 continuous training, DVC + MLflow lineage, Kafka streaming, and Evidently AI KS drift monitoring, while remaining deployable both on a 16 GB developer workstation and on Kubernetes clusters.

## Decision
1. **Feast Topology**: Use **PostgreSQL** for the Feast SQL Registry, MLflow metadata, and Policy Guard transactional state; **Parquet on MinIO (`s3://`)** for Feast's offline store (with an optional Postgres `offline_warehouse` table mirror); and **Redis** for sub-10ms online serving.
2. **MLflow Governance**: Use **Model Aliases (`@champion`, `@challenger`)** instead of deprecated Stages, combined with mandatory MLflow input/output signature validation before promotion.
3. **KFP v2 Dual Execution Profile**: Author all workflows strictly in KFP v2 DSL compiled to IR YAML (`retraining_pipeline.yaml`), running via `kfp.local` (`local_runner`) on constrained single-host setups and via `kfp.Client` (`kfp_cluster`) on Kubernetes/KinD.
4. **KS Drift Anti-Noise Guard**: Pair Evidently KS `p < 0.05` with KS $D \ge 0.10$ effect-size filtering, capped KS sample size (`<= 1000`), and a PostgreSQL Policy Guard state machine.

## Consequences
- **Pros**: Eliminates SQLite registry locking, avoids 16 GB RAM OOM crashes during local development while retaining 100% KFP v2 portability, prevents MLflow schema-drift outages, and stops false-positive retraining storms.
- **Cons**: Dual execution runner adds a lightweight abstraction (`pipelines/runner.py`), and Profile B (KinD KFP Standalone) still requires `>= 12 GB` free container RAM when enabled.

## Alternatives Considered
- **Pure `PostgreSQLOfflineStore` without Parquet**: Rejected as primary offline store because Feast treats Postgres offline store as community `contrib` and row-oriented analytical scans degrade at scale.
- **MLflow Stages (`Staging`/`Production`)**: Rejected because Stages are deprecated in MLflow 2.x/3.x and lack clean multi-alias rollback ergonomics.

