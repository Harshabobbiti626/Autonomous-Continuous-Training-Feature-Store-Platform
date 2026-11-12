"""Non-blocking aiokafka telemetry producer with bounded queue circuit breaker."""

from __future__ import annotations

import asyncio
import contextlib

from aiokafka import AIOKafkaProducer

from mlops_common.config import PlatformSettings
from mlops_common.logging import get_logger
from mlops_common.schema_registry import AsyncSchemaRegistryContractClient, SchemaContractError
from mlops_common.schemas import InferenceEvent
from services.inference.app.metrics import KAFKA_EMIT_TOTAL

logger = get_logger(__name__)


class AsyncTelemetryProducer:
    """Buffers inference events in memory and ships them asynchronously to Kafka."""

    def __init__(
        self,
        settings: PlatformSettings,
        *,
        schema_client: AsyncSchemaRegistryContractClient | None = None,
    ) -> None:
        self.settings = settings
        self.schema_client = schema_client or AsyncSchemaRegistryContractClient(settings)
        self._queue: asyncio.Queue[InferenceEvent] = asyncio.Queue(
            maxsize=settings.kafka_producer_queue_maxsize
        )
        self._producer: AIOKafkaProducer | None = None
        self._worker_task: asyncio.Task[None] | None = None
        self._stopping = False

    async def start(self) -> None:
        """Start the AIOKafkaProducer, warm schema contract, and spawn drain worker."""
        self._stopping = False
        if self.settings.schema_registry_enabled:
            with contextlib.suppress(Exception):
                await self.schema_client.ensure_topic_schema(
                    self.settings.kafka_topic_inference,
                    InferenceEvent,
                )
        self._producer = AIOKafkaProducer(
            bootstrap_servers=self.settings.kafka_bootstrap_servers,
            acks=1,
            request_timeout_ms=3000,
        )
        try:
            await self._producer.start()
        except Exception as exc:
            logger.warning(
                "Kafka producer unavailable at startup (circuit-breaker active): %s",
                exc,
            )
            self._producer = None
        self._worker_task = asyncio.create_task(self._drain_loop())

    async def stop(self) -> None:
        """Drain pending events briefly and close Kafka/Schema Registry gracefully."""
        self._stopping = True
        if self._worker_task is not None:
            self._worker_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._worker_task
        if self._producer is not None:
            with contextlib.suppress(Exception):
                await self._producer.stop()
        with contextlib.suppress(Exception):
            await self.schema_client.close()

    async def serialize_event(self, event: InferenceEvent) -> bytes:
        """Validate and serialize an InferenceEvent with Schema Registry framing."""
        return await self.schema_client.encode_event(
            self.settings.kafka_topic_inference,
            event,
        )

    @property
    def queue_depth(self) -> int:
        """Current buffered event count waiting in the async telemetry queue."""
        return self._queue.qsize()

    def enqueue(self, event: InferenceEvent) -> bool:
        """Non-blocking enqueue; drops telemetry cleanly if queue is saturated."""
        try:
            self._queue.put_nowait(event)
            return True
        except asyncio.QueueFull:
            KAFKA_EMIT_TOTAL.labels(status="dropped_queue_full").inc()
            return False

    async def _ensure_connected(self) -> bool:
        if self._producer is not None:
            return True
        try:
            candidate = AIOKafkaProducer(
                bootstrap_servers=self.settings.kafka_bootstrap_servers,
                acks=1,
                request_timeout_ms=3000,
            )
            await candidate.start()
            self._producer = candidate
            return True
        except Exception:
            return False

    async def _drain_loop(self) -> None:
        while not self._stopping:
            event = await self._queue.get()
            try:
                encoded_value = await self.serialize_event(event)
                if not await self._ensure_connected():
                    KAFKA_EMIT_TOTAL.labels(status="error").inc()
                    await asyncio.sleep(1.0)
                    continue
                assert self._producer is not None
                await self._producer.send_and_wait(
                    self.settings.kafka_topic_inference,
                    key=event.customer_id.encode("utf-8"),
                    value=encoded_value,
                )
                KAFKA_EMIT_TOTAL.labels(status="sent").inc()
            except SchemaContractError as exc:
                KAFKA_EMIT_TOTAL.labels(status="schema_error").inc()
                logger.warning("Kafka schema contract error: %s", exc)
            except Exception as exc:
                KAFKA_EMIT_TOTAL.labels(status="error").inc()
                logger.warning("Kafka emit failed: %s", exc)
                if self._producer is not None:
                    with contextlib.suppress(Exception):
                        await self._producer.stop()
                    self._producer = None
            finally:
                self._queue.task_done()
