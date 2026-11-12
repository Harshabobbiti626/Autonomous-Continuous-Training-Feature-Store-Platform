"""Prometheus instrumentation for the FastAPI inference service."""

from prometheus_client import Counter, Gauge, Histogram

INFERENCE_REQUESTS_TOTAL = Counter(
    "inference_requests_total",
    "Total inference prediction requests processed.",
    labelnames=["status", "model_version"],
)

INFERENCE_LATENCY_SECONDS = Histogram(
    "inference_latency_seconds",
    "End-to-end inference request latency in seconds.",
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
)

FEAST_ONLINE_LATENCY_SECONDS = Histogram(
    "feast_online_lookup_seconds",
    "Feast Redis online feature retrieval latency in seconds.",
    buckets=(0.001, 0.003, 0.005, 0.01, 0.025, 0.05, 0.1),
)

FEAST_ONLINE_FALLBACK_TOTAL = Counter(
    "feast_online_fallback_total",
    "Count of online feature lookups that fell back to default values.",
    labelnames=["feature_name"],
)

FEAST_CIRCUIT_ERRORS_TOTAL = Counter(
    "feast_online_circuit_errors_total",
    "Count of Feast online store failures or open-circuit degraded fallbacks.",
)

KAFKA_EMIT_TOTAL = Counter(
    "inference_kafka_emit_total",
    "Inference telemetry events sent or dropped by the async Kafka producer.",
    labelnames=["status"],
)

ACTIVE_MODEL_VERSION = Gauge(
    "inference_active_model_version",
    "Currently loaded champion model version info.",
    labelnames=["model_name", "alias", "version"],
)

