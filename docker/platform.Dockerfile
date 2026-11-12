FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_SYSTEM_PYTHON=1 \
    PYTHONPATH=/app

RUN apt-get update && \
    apt-get install -y --no-install-recommends git curl ca-certificates && \
    rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.6.14 /uv /usr/local/bin/uv

RUN groupadd --gid 10001 mlops && \
    useradd --uid 10001 --gid mlops --create-home mlops

WORKDIR /app

COPY pyproject.toml .python-version README.md* ./
COPY src ./src
COPY feature_repo ./feature_repo
COPY pipelines ./pipelines
COPY services ./services
COPY data_sim ./data_sim

RUN uv pip install --system --no-cache . && chown -R mlops:mlops /app

USER mlops
