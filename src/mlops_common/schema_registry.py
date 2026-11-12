"""Confluent Schema Registry REST client and Confluent 5-byte wire codec."""

from __future__ import annotations

import argparse
import asyncio
import json
import struct
import threading
from dataclasses import dataclass
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from mlops_common.config import PlatformSettings, get_settings
from mlops_common.logging import get_logger
from mlops_common.schemas import DriftAlertEvent, InferenceEvent, RetrainingAuditEvent

logger = get_logger(__name__)

TModel = TypeVar("TModel", bound=BaseModel)

WIRE_MAGIC_BYTE = 0
WIRE_HEADER_STRUCT = struct.Struct(">bI")
JSON_SCHEMA_DRAFT = "http://json-schema.org/draft-07/schema#"
SR_HEADERS = {
    "Accept": "application/vnd.schemaregistry.v1+json, application/json",
    "Content-Type": "application/vnd.schemaregistry.v1+json",
}


class SchemaContractError(RuntimeError):
    """Raised when event serialization or validation violates its contract."""


@dataclass(frozen=True)
class TopicContract:
    """Binding between a Kafka topic, Schema Registry subject, and Pydantic contract."""

    topic: str
    subject: str
    model_cls: type[BaseModel]
    compatibility: str


def build_topic_contracts(settings: PlatformSettings) -> tuple[TopicContract, ...]:
    """Build canonical TopicNameStrategy contracts from platform settings."""
    compat = settings.schema_registry_compatibility
    return (
        TopicContract(
            topic=settings.kafka_topic_inference,
            subject=f"{settings.kafka_topic_inference}-value",
            model_cls=InferenceEvent,
            compatibility=compat,
        ),
        TopicContract(
            topic=settings.kafka_topic_drift_alerts,
            subject=f"{settings.kafka_topic_drift_alerts}-value",
            model_cls=DriftAlertEvent,
            compatibility=compat,
        ),
        TopicContract(
            topic=settings.kafka_topic_retrain_events,
            subject=f"{settings.kafka_topic_retrain_events}-value",
            model_cls=RetrainingAuditEvent,
            compatibility=compat,
        ),
    )


def encode_wire_message(schema_id: int, json_bytes: bytes) -> bytes:
    """Frame UTF-8 JSON payload using Confluent 5-byte magic header + uint32 ID."""
    if schema_id < 0:
        raise SchemaContractError(f"Schema ID must be non-negative, got {schema_id}")
    return WIRE_HEADER_STRUCT.pack(WIRE_MAGIC_BYTE, schema_id) + json_bytes


def decode_wire_message(raw_payload: bytes) -> tuple[int, bytes]:
    """Unpack Confluent wire header into (schema_id, utf8_json_bytes)."""
    if len(raw_payload) < WIRE_HEADER_STRUCT.size:
        raise SchemaContractError(
            f"Payload shorter than Confluent 5-byte wire header ({len(raw_payload)} bytes)"
        )
    magic, schema_id = WIRE_HEADER_STRUCT.unpack_from(raw_payload, 0)
    if magic != WIRE_MAGIC_BYTE:
        raise SchemaContractError(
            f"Missing or invalid Confluent wire magic byte: expected 0x00, got 0x{magic & 0xFF:02x}"
        )
    return schema_id, raw_payload[WIRE_HEADER_STRUCT.size :]


def export_json_schema(model_cls: type[BaseModel]) -> dict[str, Any]:
    """Export Pydantic v2 model schema annotated as Draft-07 JSON Schema."""
    schema = model_cls.model_json_schema()
    schema.setdefault("$schema", JSON_SCHEMA_DRAFT)
    schema.setdefault("title", model_cls.__name__)
    return schema


class _SchemaContractCore:
    """Shared thread-safe schema registry cache, protocol formatting, and validation."""

    def __init__(self, settings: PlatformSettings) -> None:
        self.settings = settings
        self.base_url = settings.schema_registry_url.rstrip("/")
        self._lock = threading.Lock()
        self._subject_ids: dict[str, int] = {}
        self._id_schemas: dict[int, dict[str, Any]] = {}
        self._id_subjects: dict[int, set[str]] = {}

    @staticmethod
    def subject_for_topic(topic: str) -> str:
        return f"{topic}-value"

    def get_cached_subject_id(self, subject: str) -> int | None:
        with self._lock:
            return self._subject_ids.get(subject)

    def get_cached_schema(self, schema_id: int) -> dict[str, Any] | None:
        with self._lock:
            return self._id_schemas.get(schema_id)

    def get_cached_subjects(self, schema_id: int) -> set[str] | None:
        with self._lock:
            return self._id_subjects.get(schema_id)

    def build_config_payload(self) -> dict[str, str]:
        return {"compatibility": self.settings.schema_registry_compatibility}

    @staticmethod
    def build_schema_payload(model_cls: type[BaseModel]) -> dict[str, str]:
        schema_dict = export_json_schema(model_cls)
        return {
            "schemaType": "JSON",
            "schema": json.dumps(schema_dict, separators=(",", ":"), sort_keys=True),
        }

    def handle_config_response(self, subject: str, response: httpx.Response) -> None:
        if response.status_code >= 400:
            raise SchemaContractError(
                f"Failed to configure compatibility for '{subject}': "
                f"HTTP {response.status_code} {response.text}"
            )

    def handle_register_response(self, subject: str, response: httpx.Response) -> int:
        if response.status_code == 409:
            raise SchemaContractError(
                f"Incompatible schema evolution for '{subject}': {response.text}"
            )
        if response.status_code >= 400:
            raise SchemaContractError(
                f"Schema registration failed for '{subject}': "
                f"HTTP {response.status_code} {response.text}"
            )
        body = response.json()
        schema_id = body.get("id")
        if not isinstance(schema_id, int):
            raise SchemaContractError(
                f"Unexpected Schema Registry registration response for '{subject}': {body}"
            )
        with self._lock:
            self._subject_ids[subject] = schema_id
        return schema_id

    @staticmethod
    def handle_compatibility_response(subject: str, response: httpx.Response) -> bool:
        if response.status_code == 404:
            return True
        if response.status_code >= 400:
            raise SchemaContractError(
                f"Compatibility check failed for '{subject}': "
                f"HTTP {response.status_code} {response.text}"
            )
        return bool(response.json().get("is_compatible", False))

    def handle_lookup_response(
        self,
        schema_id: int,
        schema_response: httpx.Response,
        versions_response: httpx.Response | None,
    ) -> dict[str, Any]:
        if schema_response.status_code == 404:
            raise SchemaContractError(
                f"Schema ID {schema_id} is not registered in Schema Registry"
            )
        if schema_response.status_code >= 400:
            raise SchemaContractError(
                f"Schema lookup failed for ID {schema_id}: "
                f"HTTP {schema_response.status_code} {schema_response.text}"
            )
        body = schema_response.json()
        schema_type = body.get("schemaType", "JSON")
        if schema_type != "JSON":
            raise SchemaContractError(
                f"Unsupported schemaType '{schema_type}' for schema ID {schema_id}; expected JSON"
            )
        raw_schema = body.get("schema")
        if not isinstance(raw_schema, str):
            raise SchemaContractError(f"Malformed schema payload for ID {schema_id}: {body}")
        try:
            parsed_schema = json.loads(raw_schema)
        except json.JSONDecodeError as exc:
            raise SchemaContractError(f"Invalid JSON schema stored under ID {schema_id}") from exc
        if not isinstance(parsed_schema, dict):
            raise SchemaContractError(f"Schema ID {schema_id} did not resolve to a JSON object")

        subjects: set[str] = set()
        if versions_response is not None and versions_response.status_code == 200:
            entries = versions_response.json()
            if isinstance(entries, list):
                for entry in entries:
                    if isinstance(entry, dict) and isinstance(entry.get("subject"), str):
                        subjects.add(entry["subject"])

        with self._lock:
            self._id_schemas[schema_id] = parsed_schema
            self._id_subjects[schema_id] = subjects
        return parsed_schema

    def verify_ownership(
        self,
        *,
        subject: str,
        schema_id: int,
        schema_dict: dict[str, Any],
        expected_model: type[BaseModel],
    ) -> None:
        title = schema_dict.get("title")
        if isinstance(title, str) and title != expected_model.__name__:
            raise SchemaContractError(
                f"Schema ID {schema_id} title '{title}' does not match contract "
                f"'{expected_model.__name__}'"
            )
        bound_subjects = self.get_cached_subjects(schema_id)
        if bound_subjects and subject not in bound_subjects:
            raise SchemaContractError(
                f"Schema ID {schema_id} is bound to {sorted(bound_subjects)}, "
                f"not expected subject '{subject}'"
            )

    @staticmethod
    def validate_model_json(raw_json_bytes: bytes, model_cls: type[TModel]) -> TModel:
        try:
            text = raw_json_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise SchemaContractError(f"Payload is not valid UTF-8: {exc}") from exc
        try:
            return model_cls.model_validate_json(text)
        except ValidationError as exc:
            raise SchemaContractError(
                f"{model_cls.__name__} contract validation failed: {exc}"
            ) from exc


class SchemaRegistryContractClient:
    """Synchronous Confluent Schema Registry client for workers and CLI tooling."""

    def __init__(
        self,
        settings: PlatformSettings,
        *,
        transport: httpx.BaseTransport | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        self.settings = settings
        self.core = _SchemaContractCore(settings)
        self._owns_client = client is None
        self._client = client or httpx.Client(
            base_url=self.core.base_url,
            timeout=settings.schema_registry_timeout_seconds,
            headers=SR_HEADERS,
            transport=transport,
        )

    def close(self) -> None:
        """Close owned httpx Client."""
        if self._owns_client:
            self._client.close()

    def register_schema(
        self,
        subject: str,
        model_cls: type[BaseModel],
        *,
        set_compatibility: bool = True,
    ) -> int:
        """Register or resolve the schema ID for a subject in Confluent Schema Registry."""
        if set_compatibility:
            cfg_resp = self._client.put(
                f"/config/{subject}",
                json=self.core.build_config_payload(),
            )
            self.core.handle_config_response(subject, cfg_resp)

        reg_resp = self._client.post(
            f"/subjects/{subject}/versions",
            json=self.core.build_schema_payload(model_cls),
        )
        return self.core.handle_register_response(subject, reg_resp)

    def check_compatibility(self, subject: str, model_cls: type[BaseModel]) -> bool:
        """Check whether candidate Pydantic contract is compatible with latest version."""
        resp = self._client.post(
            f"/compatibility/subjects/{subject}/versions/latest",
            json=self.core.build_schema_payload(model_cls),
        )
        return self.core.handle_compatibility_response(subject, resp)

    def ensure_topic_schema(self, topic: str, model_cls: type[BaseModel]) -> int:
        """Return cached schema ID for topic-value or register it lazily."""
        subject = self.core.subject_for_topic(topic)
        cached = self.core.get_cached_subject_id(subject)
        if cached is not None:
            return cached
        return self.register_schema(subject, model_cls)

    def verify_schema_id(
        self,
        *,
        topic: str,
        schema_id: int,
        model_cls: type[BaseModel],
    ) -> dict[str, Any]:
        """Resolve schema ID from Schema Registry and verify contract ownership."""
        subject = self.core.subject_for_topic(topic)
        schema_dict = self.core.get_cached_schema(schema_id)
        if schema_dict is None:
            schema_resp = self._client.get(f"/schemas/ids/{schema_id}")
            versions_resp = self._client.get(f"/schemas/ids/{schema_id}/versions")
            schema_dict = self.core.handle_lookup_response(
                schema_id, schema_resp, versions_resp
            )
        self.core.verify_ownership(
            subject=subject,
            schema_id=schema_id,
            schema_dict=schema_dict,
            expected_model=model_cls,
        )
        return schema_dict

    def encode_event(
        self,
        topic: str,
        event: BaseModel,
        *,
        strict: bool | None = None,
    ) -> bytes:
        """Encode Pydantic event using Confluent 5-byte Schema Registry framing."""
        json_bytes = event.model_dump_json().encode("utf-8")
        if not self.settings.schema_registry_enabled:
            return json_bytes

        use_strict = self.settings.schema_registry_strict if strict is None else strict
        try:
            schema_id = self.ensure_topic_schema(topic, type(event))
        except httpx.HTTPError as exc:
            if use_strict:
                raise SchemaContractError(
                    f"Schema Registry unreachable during encode for '{topic}': {exc}"
                ) from exc
            logger.warning(
                "Schema Registry unreachable for '%s' (non-strict fallback to plain JSON): %s",
                topic,
                exc,
            )
            return json_bytes
        return encode_wire_message(schema_id, json_bytes)

    def decode_event(
        self,
        topic: str,
        raw_payload: bytes,
        model_cls: type[TModel],
        *,
        strict: bool | None = None,
    ) -> TModel:
        """Decode and validate Kafka message against Schema Registry + Pydantic contract."""
        if not self.settings.schema_registry_enabled:
            return self.core.validate_model_json(raw_payload, model_cls)

        use_strict = self.settings.schema_registry_strict if strict is None else strict
        has_magic = raw_payload[:1] == bytes([WIRE_MAGIC_BYTE])

        if not has_magic:
            if use_strict:
                decode_wire_message(raw_payload)
            return self.core.validate_model_json(raw_payload, model_cls)

        schema_id, json_bytes = decode_wire_message(raw_payload)
        try:
            self.verify_schema_id(topic=topic, schema_id=schema_id, model_cls=model_cls)
        except httpx.HTTPError as exc:
            if use_strict:
                raise SchemaContractError(
                    f"Schema Registry unreachable verifying schema ID {schema_id}: {exc}"
                ) from exc
            logger.warning(
                "Schema Registry unreachable verifying ID %s (non-strict local model check): %s",
                schema_id,
                exc,
            )
        return self.core.validate_model_json(json_bytes, model_cls)

    def register_all_contracts(self) -> dict[str, int]:
        """Register all canonical platform Kafka contracts and return {subject: schema_id}."""
        registered: dict[str, int] = {}
        for contract in build_topic_contracts(self.settings):
            schema_id = self.register_schema(contract.subject, contract.model_cls)
            registered[contract.subject] = schema_id
            logger.info(
                "Registered Schema Registry contract subject=%s model=%s schema_id=%d compat=%s",
                contract.subject,
                contract.model_cls.__name__,
                schema_id,
                contract.compatibility,
            )
        return registered


class AsyncSchemaRegistryContractClient:
    """Asynchronous Confluent Schema Registry client for aiokafka services."""

    def __init__(
        self,
        settings: PlatformSettings,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.settings = settings
        self.core = _SchemaContractCore(settings)
        self._owns_client = client is None
        self._lock = asyncio.Lock()
        self._client = client or httpx.AsyncClient(
            base_url=self.core.base_url,
            timeout=settings.schema_registry_timeout_seconds,
            headers=SR_HEADERS,
            transport=transport,
        )

    async def close(self) -> None:
        """Close owned async httpx client."""
        if self._owns_client:
            await self._client.aclose()

    async def register_schema(
        self,
        subject: str,
        model_cls: type[BaseModel],
        *,
        set_compatibility: bool = True,
    ) -> int:
        """Register or resolve the schema ID asynchronously."""
        if set_compatibility:
            cfg_resp = await self._client.put(
                f"/config/{subject}",
                json=self.core.build_config_payload(),
            )
            self.core.handle_config_response(subject, cfg_resp)

        reg_resp = await self._client.post(
            f"/subjects/{subject}/versions",
            json=self.core.build_schema_payload(model_cls),
        )
        return self.core.handle_register_response(subject, reg_resp)

    async def ensure_topic_schema(self, topic: str, model_cls: type[BaseModel]) -> int:
        """Return cached schema ID or register once under an async lock."""
        subject = self.core.subject_for_topic(topic)
        cached = self.core.get_cached_subject_id(subject)
        if cached is not None:
            return cached
        async with self._lock:
            cached_again = self.core.get_cached_subject_id(subject)
            if cached_again is not None:
                return cached_again
            return await self.register_schema(subject, model_cls)

    async def encode_event(
        self,
        topic: str,
        event: BaseModel,
        *,
        strict: bool | None = None,
    ) -> bytes:
        """Encode Pydantic event into Confluent wire format asynchronously."""
        json_bytes = event.model_dump_json().encode("utf-8")
        if not self.settings.schema_registry_enabled:
            return json_bytes

        use_strict = self.settings.schema_registry_strict if strict is None else strict
        try:
            schema_id = await self.ensure_topic_schema(topic, type(event))
        except httpx.HTTPError as exc:
            if use_strict:
                raise SchemaContractError(
                    f"Schema Registry unreachable during async encode for '{topic}': {exc}"
                ) from exc
            logger.warning(
                "Schema Registry unreachable for '%s' (non-strict fallback to plain JSON): %s",
                topic,
                exc,
            )
            return json_bytes
        return encode_wire_message(schema_id, json_bytes)


def main() -> None:
    """CLI utility to check compatibility or register all Kafka event schemas."""
    parser = argparse.ArgumentParser(
        description="Register or verify Confluent Schema Registry event contracts."
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Only check compatibility against latest registered subject versions.",
    )
    args = parser.parse_args()

    settings = get_settings()
    client = SchemaRegistryContractClient(settings)
    try:
        if args.check_only:
            incompatible: list[str] = []
            for contract in build_topic_contracts(settings):
                ok = client.check_compatibility(contract.subject, contract.model_cls)
                status = "COMPATIBLE" if ok else "INCOMPATIBLE"
                print(f"{contract.subject}: {status}")
                if not ok:
                    incompatible.append(contract.subject)
            if incompatible:
                raise SystemExit(1)
        else:
            registered = client.register_all_contracts()
            for subject, schema_id in registered.items():
                print(f"{subject} -> schema_id={schema_id}")
    finally:
        client.close()


if __name__ == "__main__":
    main()

