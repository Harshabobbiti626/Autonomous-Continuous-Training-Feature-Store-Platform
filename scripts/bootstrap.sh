#!/usr/bin/env bash
set -euo pipefail

echo "==> Bootstrapping Autonomous Continuous Training & Feature Store Platform"

if [ ! -f ".env" ]; then
  cp .env.example .env
  echo "Created .env from .env.example"
fi

echo "[1/6] Syncing Python 3.12 virtual environment..."
uv sync --python 3.12

echo "[2/6] Starting core infrastructure containers (Postgres, Redis, MinIO, Kafka, Schema Registry, MLflow)..."
docker compose up -d postgres redis minio minio-init kafka kafka-init schema-registry mlflow

echo "[3/6] Waiting for MLflow & Schema Registry health endpoints..."
until curl -sf http://localhost:5000/health >/dev/null 2>&1 && curl -sf http://localhost:8081/subjects >/dev/null 2>&1; do
  sleep 2
done

echo "[3b/6] Registering Kafka JSON Schema contracts (BACKWARD compatibility)..."
uv run python -m mlops_common.schema_registry

echo "[4/6] Generating baseline historical dataset -> MinIO Parquet + Postgres..."
uv run python -m data_sim.generate_historical --mode baseline --write-postgres

echo "[5/6] Applying Feast feature definitions & materializing to Redis..."
(
  cd feature_repo
  uv run feast apply
  uv run feast materialize-incremental "$(date -u +'%Y-%m-%dT%H:%M:%SZ')"
)

echo "[6/6] Compiling KFP v2 pipeline & training initial @champion v1..."
uv run python -m pipelines.runner --reason bootstrap

echo "==> Bootstrap complete! Start app services with: docker compose --profile app up -d"

