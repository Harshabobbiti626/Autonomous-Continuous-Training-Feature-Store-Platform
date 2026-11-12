FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN groupadd --gid 10001 mlflow && \
    useradd --uid 10001 --gid mlflow --create-home mlflow && \
    pip install --no-cache-dir \
    "mlflow>=2.18,<4.0" \
    "prometheus-flask-exporter>=0.23,<1.0" \
    "psycopg[binary]>=3.2,<4.0" \
    "boto3>=1.35,<2.0"

USER mlflow
WORKDIR /home/mlflow

EXPOSE 5000

