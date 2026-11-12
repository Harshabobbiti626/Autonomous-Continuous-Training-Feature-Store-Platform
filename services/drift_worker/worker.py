"""Kafka consumer worker running Evidently KS drift evaluations per window."""

from __future__ import annotations

import signal
from datetime import UTC, datetime
from typing import Any

import pandas as pd
from confluent_kafka import Consumer, Producer
from prometheus_client import Counter, Gauge, start_http_server

from mlops_common.config import PlatformSettings, get_settings
from mlops_common.logging import configure_logging, get_logger
from mlops_common.schema_registry import SchemaContractError, SchemaRegistryContractClient
from mlops_common.schemas import DriftAlertEvent, InferenceEvent
from mlops_common.storage import S3StorageClient
from services.drift_worker.baseline_sync import BaselineSyncer
from services.drift_worker.detector import DriftEvaluationResult, KSDriftDetector

logger = get_logger(__name__)

DRIFT_WINDOWS_TOTAL = Counter(
    "drift_worker_windows_evaluated_total",
    "Total inference windows evaluated by Evidently AI.",
    labelnames=["drift_detected"],
)

DRIFT_SHARE_GAUGE = Gauge(
    "drift_worker_feature_share",
    "Proportion of monitored features exceeding KS + effect-size thresholds.",
)

DRIFT_KS_PVALUE_GAUGE = Gauge(
    "drift_worker_ks_pvalue",
    "Kolmogorov-Smirnov p-value per numerical feature.",
    labelnames=["feature"],
)

DRIFT_KS_STAT_GAUGE = Gauge(
    "drift_worker_ks_statistic",
    "Kolmogorov-Smirnov D effect-size statistic per numerical feature.",
    labelnames=["feature"],
)

DRIFT_DLQ_TOTAL = Counter(
    "drift_worker_dlq_messages_total",
    "Malformed inference messages routed to the dead-letter topic.",
)

DRIFT_CONTRACT_ERRORS_TOTAL = Counter(
    "drift_worker_schema_contract_errors_total",
    "Schema Registry contract violations encountered on Kafka messages.",
)


class DriftWorker:
    """Consumes ml.inference.events, runs KS drift windows, and emits alerts."""

    def __init__(
        self,
        settings: PlatformSettings,
        *,
        schema_client: SchemaRegistryContractClient | None = None,
        baseline_syncer: BaselineSyncer | None = None,
        consumer: Any | None = None,
        producer: Any | None = None,
    ) -> None:
        self.settings = settings
        self.baseline_syncer = baseline_syncer or BaselineSyncer(settings)
        self.detector = KSDriftDetector(settings)
        self.s3 = S3StorageClient(settings)
        self.schema_client = schema_client or SchemaRegistryContractClient(settings)
        self._running = True
        self._buffer: list[InferenceEvent] = []
        self._consumer = consumer or Consumer(
            {
                "bootstrap.servers": settings.kafka_bootstrap_servers,
                "group.id": settings.kafka_consumer_group_drift,
                "auto.offset.reset": "earliest",
                "enable.auto.commit": False,
            }
        )
        self._producer = producer or Producer(
            {"bootstrap.servers": settings.kafka_bootstrap_servers}
        )

    def _publish_dlq(self, raw_payload: bytes, reason: str) -> None:
        DRIFT_DLQ_TOTAL.inc()
        self._producer.produce(
            self.settings.kafka_topic_inference_dlq,
            value=raw_payload,
            headers={
                "error": reason.encode("utf-8"),
                "source_topic": self.settings.kafka_topic_inference.encode("utf-8"),
            },
        )
        self._producer.flush(timeout=2.0)

    def decode_inference_event(self, raw_payload: bytes) -> InferenceEvent:
        """Decode wire-framed inference event against Schema Registry + Pydantic contract."""
        return self.schema_client.decode_event(
            self.settings.kafka_topic_inference,
            raw_payload,
            InferenceEvent,
        )

    def encode_drift_alert(self, alert: DriftAlertEvent) -> bytes:
        """Encode DriftAlertEvent using Confluent Schema Registry wire framing."""
        return self.schema_client.encode_event(
            self.settings.kafka_topic_drift_alerts,
            alert,
        )

    def _publish_metrics(self, result: DriftEvaluationResult) -> None:
        DRIFT_WINDOWS_TOTAL.labels(drift_detected=str(result.drift_detected).lower()).inc()
        DRIFT_SHARE_GAUGE.set(result.drift_share)
        for feat, pval in result.ks_pvalues.items():
            DRIFT_KS_PVALUE_GAUGE.labels(feature=feat).set(pval)
        for feat, stat in result.effect_sizes.items():
            DRIFT_KS_STAT_GAUGE.labels(feature=feat).set(stat)

    def evaluate_buffer(self) -> DriftAlertEvent | None:
        """Evaluate accumulated feature window against active @champion baseline."""
        if len(self._buffer) < self.settings.drift_min_samples:
            return None

        latest_version = self._buffer[-1].model_version
        baseline = self.baseline_syncer.get_reference(expected_version=latest_version)
        if baseline is None:
            logger.warning("Skipping drift evaluation; no champion reference baseline cached yet.")
            return None

        current_df = pd.DataFrame([ev.features for ev in self._buffer])
        result = self.detector.evaluate(
            reference_df=baseline.reference_df,
            current_df=current_df,
        )
        self._publish_metrics(result)

        ts_slug = datetime.now(UTC).strftime("%Y-%m-%dT%H-%M-%SZ")
        base_prefix = f"reports/{self.settings.mlflow_model_name}/{ts_slug}"
        report_uri = self.s3.put_text(
            result.html_report,
            self.settings.s3_bucket_drift,
            f"{base_prefix}/drift_report.html",
            content_type="text/html",
        )
        self.s3.put_json(
            {
                "drift_detected": result.drift_detected,
                "drift_share": result.drift_share,
                "drifted_columns": result.drifted_columns,
                "ks_pvalues": result.ks_pvalues,
                "effect_sizes": result.effect_sizes,
            },
            self.settings.s3_bucket_drift,
            f"{base_prefix}/summary.json",
        )

        if not result.drift_detected:
            logger.info(
                "Window evaluated (%d events): no significant drift (share=%.2f)",
                len(self._buffer),
                result.drift_share,
            )
            return None

        alert = DriftAlertEvent(
            model_name=self.settings.mlflow_model_name,
            champion_version=baseline.champion_version,
            window_size=len(self._buffer),
            drifted_features_count=len(result.drifted_columns),
            total_features_count=result.total_features_count,
            drift_share=result.drift_share,
            drifted_columns=result.drifted_columns,
            ks_pvalues=result.ks_pvalues,
            effect_sizes=result.effect_sizes,
            report_uri=report_uri,
        )
        alert_payload = self.encode_drift_alert(alert)
        self._producer.produce(
            self.settings.kafka_topic_drift_alerts,
            key=alert.model_name.encode("utf-8"),
            value=alert_payload,
        )
        self._producer.flush(timeout=5.0)
        logger.warning(
            "DRIFT ALERT emitted (%s): drifted=%s share=%.2f",
            alert.alert_id,
            alert.drifted_columns,
            alert.drift_share,
        )
        return alert

    def ingest_message_bytes(self, raw_payload: bytes) -> bool:
        """Validate a raw Kafka message via Schema Registry and buffer valid events."""
        try:
            event = self.decode_inference_event(raw_payload)
        except SchemaContractError as exc:
            DRIFT_CONTRACT_ERRORS_TOTAL.inc()
            self._publish_dlq(raw_payload, str(exc))
            return False
        except Exception as exc:
            self._publish_dlq(raw_payload, str(exc))
            return False
        self._buffer.append(event)
        return True

    def run_forever(self) -> None:
        """Start Prometheus metrics server and consume Kafka inference telemetry."""
        start_http_server(self.settings.drift_worker_metrics_port)
        self._consumer.subscribe([self.settings.kafka_topic_inference])
        logger.info(
            "Evidently drift worker listening on %s (metrics port %s)",
            self.settings.kafka_topic_inference,
            self.settings.drift_worker_metrics_port,
        )

        def _stop(*_: Any) -> None:
            self._running = False

        signal.signal(signal.SIGINT, _stop)
        signal.signal(signal.SIGTERM, _stop)

        try:
            while self._running:
                msg = self._consumer.poll(timeout=1.0)
                if msg is None:
                    continue
                if msg.error():
                    logger.error("Kafka consumer error: %s", msg.error())
                    continue

                raw = msg.value()
                if raw is None:
                    self._consumer.commit(message=msg, asynchronous=False)
                    continue

                if not self.ingest_message_bytes(raw):
                    self._consumer.commit(message=msg, asynchronous=False)
                    continue

                if len(self._buffer) >= self.settings.drift_window_size:
                    self.evaluate_buffer()
                    self._buffer.clear()
                    self._consumer.commit(message=msg, asynchronous=False)
        finally:
            self._consumer.close()
            self._producer.flush(timeout=5.0)
            self.schema_client.close()


def main() -> None:
    settings = get_settings()
    configure_logging("evidently-drift-worker", settings.log_level)
    worker = DriftWorker(settings)
    worker.run_forever()


if __name__ == "__main__":
    main()
