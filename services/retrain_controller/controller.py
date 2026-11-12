"""Kafka consumer & Prometheus-instrumented Retraining Controller service."""

from __future__ import annotations

import os
import signal
from typing import Any

from confluent_kafka import Consumer, Producer
from prometheus_client import Counter, start_http_server

from mlops_common.config import PlatformSettings, get_settings
from mlops_common.logging import configure_logging, get_logger
from mlops_common.schema_registry import SchemaContractError, SchemaRegistryContractClient
from mlops_common.schemas import DriftAlertEvent, RetrainingAuditEvent
from services.retrain_controller.kfp_dispatcher import (
    count_new_labeled_rows,
    dispatch_retraining_and_notify,
)
from services.retrain_controller.policy_guard import PolicyGuard

logger = get_logger(__name__)

RETRAIN_DECISIONS_TOTAL = Counter(
    "retrain_controller_decisions_total",
    "Retraining controller policy decisions.",
    labelnames=["decision"],
)


class RetrainingController:
    """Consumes drift alerts, enforces PolicyGuard, and dispatches KFP v2 pipelines."""

    def __init__(
        self,
        settings: PlatformSettings,
        *,
        schema_client: SchemaRegistryContractClient | None = None,
        guard: PolicyGuard | None = None,
        consumer: Any | None = None,
        producer: Any | None = None,
    ) -> None:
        self.settings = settings
        self.guard = guard or PolicyGuard(settings.state_db_uri, settings)
        self.schema_client = schema_client or SchemaRegistryContractClient(settings)
        self._running = True
        self._consumer = consumer or Consumer(
            {
                "bootstrap.servers": settings.kafka_bootstrap_servers,
                "group.id": settings.kafka_consumer_group_retrain,
                "auto.offset.reset": "earliest",
                "enable.auto.commit": False,
            }
        )
        self._audit_producer = producer or Producer(
            {"bootstrap.servers": settings.kafka_bootstrap_servers}
        )
        self.inference_reload_url = os.getenv(
            "INFERENCE_RELOAD_URL",
            "http://inference-api:8000/admin/reload"
            if settings.app_env != "local"
            else f"http://localhost:{settings.inference_port}/admin/reload",
        )

    def handle_alert(self, alert: DriftAlertEvent) -> RetrainingAuditEvent:
        """Process a single DriftAlertEvent safely through PolicyGuard and KFP dispatcher."""
        cutoff = self.guard.get_last_labeled_cutoff(alert.model_name)
        fresh_rows, max_ts = count_new_labeled_rows(self.settings, cutoff)
        evaluation = self.guard.evaluate_alert(
            alert,
            new_labeled_rows_available=fresh_rows,
        )
        RETRAIN_DECISIONS_TOTAL.labels(decision=evaluation.decision).inc()

        if not evaluation.allowed or evaluation.run_id is None:
            logger.info("Retraining decision %s: %s", evaluation.decision, evaluation.reason)
            return RetrainingAuditEvent(
                model_name=alert.model_name,
                alert_id=alert.alert_id,
                decision=evaluation.decision,
                run_id=evaluation.run_id,
                reason=evaluation.reason,
            )

        run_id = evaluation.run_id
        try:
            res = dispatch_retraining_and_notify(
                settings=self.settings,
                trigger_reason=f"ks_drift_{alert.alert_id[:8]}",
                inference_reload_url=self.inference_reload_url,
            )
            self.guard.mark_run_finished(
                run_id=run_id,
                status="COMPLETED_PROMOTED",
                labeled_cutoff_at=max_ts,
                details={"kfp_run_id": res.run_id, "mode": res.mode, "status": res.status},
            )
            RETRAIN_DECISIONS_TOTAL.labels(decision="COMPLETED_PROMOTED").inc()
            return RetrainingAuditEvent(
                model_name=alert.model_name,
                alert_id=alert.alert_id,
                decision="TRIGGERED",
                run_id=run_id,
                reason=f"Pipeline {res.run_id} ({res.mode}) status={res.status}",
            )
        except Exception as exc:
            self.guard.mark_run_finished(
                run_id=run_id,
                status="FAILED",
                details={"error": str(exc)},
            )
            RETRAIN_DECISIONS_TOTAL.labels(decision="FAILED").inc()
            logger.exception("Retraining run %s failed: %s", run_id, exc)
            return RetrainingAuditEvent(
                model_name=alert.model_name,
                alert_id=alert.alert_id,
                decision="FAILED",
                run_id=run_id,
                reason=str(exc),
            )

    def decode_drift_alert(self, raw_bytes: bytes) -> DriftAlertEvent:
        """Decode DriftAlertEvent using Confluent Schema Registry wire framing."""
        return self.schema_client.decode_event(
            self.settings.kafka_topic_drift_alerts,
            raw_bytes,
            DriftAlertEvent,
        )

    def encode_audit_event(self, event: RetrainingAuditEvent) -> bytes:
        """Encode RetrainingAuditEvent using Confluent Schema Registry wire framing."""
        return self.schema_client.encode_event(
            self.settings.kafka_topic_retrain_events,
            event,
        )

    def _emit_audit(self, event: RetrainingAuditEvent) -> None:
        encoded = self.encode_audit_event(event)
        self._audit_producer.produce(
            self.settings.kafka_topic_retrain_events,
            key=event.model_name.encode("utf-8"),
            value=encoded,
        )
        self._audit_producer.flush(timeout=5.0)

    def process_alert_bytes(self, raw_bytes: bytes) -> RetrainingAuditEvent | None:
        """Validate, evaluate, and emit audit event for raw drift-alert Kafka bytes."""
        try:
            alert = self.decode_drift_alert(raw_bytes)
        except SchemaContractError as exc:
            RETRAIN_DECISIONS_TOTAL.labels(decision="INVALID_CONTRACT").inc()
            logger.error("Rejected malformed drift alert (contract violation): %s", exc)
            return None
        audit = self.handle_alert(alert)
        self._emit_audit(audit)
        return audit

    def run_forever(self) -> None:
        """Start metrics endpoint and consume drift alert messages."""
        start_http_server(self.settings.retrain_controller_port)
        self._consumer.subscribe([self.settings.kafka_topic_drift_alerts])
        logger.info(
            "Retraining controller listening on topic %s (metrics port %s)",
            self.settings.kafka_topic_drift_alerts,
            self.settings.retrain_controller_port,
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

                raw_bytes = msg.value()
                if raw_bytes is None:
                    self._consumer.commit(message=msg, asynchronous=False)
                    continue

                self.process_alert_bytes(raw_bytes)
                self._consumer.commit(message=msg, asynchronous=False)
        finally:
            self._consumer.close()
            self._audit_producer.flush(timeout=5.0)
            self.schema_client.close()


def main() -> None:
    settings = get_settings()
    configure_logging("retrain-controller", settings.log_level)
    controller = RetrainingController(settings)
    controller.run_forever()


if __name__ == "__main__":
    main()
