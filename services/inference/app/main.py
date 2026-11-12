"""FastAPI online inference service backed by Feast Redis, MLflow @champion, and Kafka."""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from mlops_common.config import PlatformSettings, get_settings
from mlops_common.logging import (
    configure_logging,
    correlation_id_ctx,
    get_logger,
    traceparent_ctx,
)
from mlops_common.ml_utils import predict_positive_probability
from mlops_common.schemas import InferenceEvent, PredictionRequest, PredictionResponse
from services.inference.app.feast_client import OnlineFeatureClient
from services.inference.app.kafka_producer import AsyncTelemetryProducer
from services.inference.app.metrics import INFERENCE_LATENCY_SECONDS, INFERENCE_REQUESTS_TOTAL
from services.inference.app.model_loader import AtomicModelHolder

logger = get_logger(__name__)

_HTTP_STATUS_TITLES: dict[int, str] = {
    400: "Bad Request",
    401: "Unauthorized",
    403: "Forbidden",
    404: "Not Found",
    422: "Unprocessable Entity",
    500: "Internal Server Error",
    503: "Service Unavailable",
}


def _problem_response(
    *,
    request: Request,
    status_code: int,
    detail: Any,
    problem_type: str = "about:blank",
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    """Build an RFC 7807 application/problem+json response."""
    request_id = getattr(request.state, "request_id", correlation_id_ctx.get())
    payload = {
        "type": problem_type,
        "title": _HTTP_STATUS_TITLES.get(status_code, "Error"),
        "status": status_code,
        "detail": detail,
        "instance": str(request.url.path),
        "request_id": request_id,
    }
    return JSONResponse(
        status_code=status_code,
        content=payload,
        media_type="application/problem+json",
        headers=headers,
    )


def _require_bearer_token(request: Request, expected_token: str, *, scope: str) -> None:
    """Validate optional Bearer token using constant-time hmac.compare_digest."""
    if not expected_token:
        return
    auth_header = request.headers.get("authorization", "")
    scheme, _, token = auth_header.partition(" ")
    if scheme.lower() != "bearer" or not token:
        raise HTTPException(
            status_code=401,
            detail=f"Missing Bearer credentials for {scope}.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    if not hmac.compare_digest(token.encode("utf-8"), expected_token.encode("utf-8")):
        raise HTTPException(
            status_code=401,
            detail=f"Invalid Bearer credentials for {scope}.",
            headers={"WWW-Authenticate": "Bearer"},
        )


async def _periodic_model_refresh(holder: AtomicModelHolder, interval_s: int) -> None:
    while True:
        await asyncio.sleep(interval_s)
        try:
            await asyncio.to_thread(holder.refresh_if_needed, False)
        except Exception as exc:
            logger.warning("Background model refresh error: %s", exc)


def create_app(
    settings: PlatformSettings | None = None,
    enable_background_tasks: bool = True,
    *,
    feature_client: OnlineFeatureClient | None = None,
    model_holder: AtomicModelHolder | None = None,
    telemetry_producer: Any | None = None,
) -> FastAPI:
    """Create configured FastAPI application instance with optional dependency injection."""
    cfg = settings or get_settings()
    configure_logging("inference-api", cfg.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        holder = model_holder or AtomicModelHolder(cfg)
        resolved_feast = feature_client or OnlineFeatureClient(cfg)
        producer = telemetry_producer or AsyncTelemetryProducer(cfg)

        app.state.settings = cfg
        app.state.model_holder = holder
        app.state.feature_client = resolved_feast
        app.state.telemetry = producer

        refresh_task: asyncio.Task[None] | None = None
        if enable_background_tasks:
            await asyncio.to_thread(holder.refresh_if_needed, True)
            await producer.start()
            refresh_task = asyncio.create_task(
                _periodic_model_refresh(holder, cfg.model_reload_interval_seconds)
            )
        try:
            yield
        finally:
            if refresh_task is not None:
                refresh_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await refresh_task
            if enable_background_tasks:
                await producer.stop()

    app = FastAPI(
        title="Autonomous Credit Risk Inference API",
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def request_context_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        req_id = request.headers.get("x-request-id") or str(uuid4())
        traceparent = request.headers.get("traceparent", "-")
        request.state.request_id = req_id
        corr_tok = correlation_id_ctx.set(req_id)
        trace_tok = traceparent_ctx.set(traceparent)
        started = time.perf_counter()
        try:
            response = await call_next(request)
        finally:
            correlation_id_ctx.reset(corr_tok)
            traceparent_ctx.reset(trace_tok)
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
        response.headers["X-Request-ID"] = req_id
        response.headers["X-Process-Time-Ms"] = str(elapsed_ms)
        return response

    @app.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
        headers = {str(k): str(v) for k, v in exc.headers.items()} if exc.headers else None
        return _problem_response(
            request=request,
            status_code=exc.status_code,
            detail=exc.detail,
            problem_type=f"https://mlops.local/errors/{exc.status_code}",
            headers=headers,
        )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        return _problem_response(
            request=request,
            status_code=422,
            detail=exc.errors(),
            problem_type="https://mlops.local/errors/validation",
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled inference API error: %s", exc)
        return _problem_response(
            request=request,
            status_code=500,
            detail="Internal server error.",
            problem_type="https://mlops.local/errors/internal",
        )

    @app.get("/")
    async def root() -> dict[str, Any]:
        holder: AtomicModelHolder = app.state.model_holder
        current = holder.current
        return {
            "service": "Autonomous Credit Risk Inference API",
            "model_version": current.version if current else None,
            "links": {
                "swagger_ui": "/docs",
                "health": "/health",
                "ready": "/ready",
                "metrics": "/metrics",
            },
        }

    @app.get("/health")
    async def health() -> dict[str, Any]:
        holder: AtomicModelHolder = app.state.model_holder
        current = holder.current
        return {
            "status": "ok",
            "model_loaded": current is not None,
            "model_version": current.version if current else None,
        }

    @app.get("/ready")
    async def ready() -> dict[str, Any]:
        holder: AtomicModelHolder = app.state.model_holder
        feature_client: OnlineFeatureClient = app.state.feature_client
        telemetry: Any = app.state.telemetry
        if holder.current is None:
            raise HTTPException(status_code=503, detail="Champion model not loaded yet.")
        breaker = getattr(feature_client, "circuit_breaker", None)
        return {
            "status": "ready",
            "model_version": holder.current.version,
            "feast_circuit_state": breaker.state if breaker is not None else "unknown",
            "telemetry_queue_depth": getattr(telemetry, "queue_depth", 0),
        }

    @app.post("/admin/reload")
    async def reload_model(request: Request) -> dict[str, Any]:
        _require_bearer_token(request, cfg.api_admin_token, scope="admin/reload")
        holder: AtomicModelHolder = app.state.model_holder
        updated = await asyncio.to_thread(holder.refresh_if_needed, True)
        current = holder.current
        return {
            "reloaded": updated,
            "model_version": current.version if current else None,
        }

    @app.post("/predict", response_model=PredictionResponse)
    async def predict(request: Request, payload: PredictionRequest) -> PredictionResponse:
        _require_bearer_token(request, cfg.api_inference_token, scope="predict")
        token = correlation_id_ctx.set(payload.request_id)
        started = time.perf_counter()
        holder: AtomicModelHolder = app.state.model_holder
        feature_client: OnlineFeatureClient = app.state.feature_client
        telemetry: AsyncTelemetryProducer = app.state.telemetry

        current = holder.current
        if current is None:
            INFERENCE_REQUESTS_TOTAL.labels(status="503", model_version="none").inc()
            correlation_id_ctx.reset(token)
            raise HTTPException(status_code=503, detail="Champion model not yet available.")

        try:
            features_df, used_fallback = await asyncio.to_thread(
                feature_client.fetch_features,
                customer_id=payload.customer_id,
                requested_loan_amount=payload.requested_loan_amount,
            )
            proba = float(predict_positive_probability(current.model, features_df)[0])
            proba = min(max(proba, 0.0), 1.0)
            pred_label = int(proba >= 0.5)

            latency_s = time.perf_counter() - started
            latency_ms = round(latency_s * 1000.0, 3)

            INFERENCE_LATENCY_SECONDS.observe(latency_s)
            INFERENCE_REQUESTS_TOTAL.labels(status="200", model_version=current.version).inc()

            event = InferenceEvent(
                request_id=payload.request_id,
                model_name=cfg.mlflow_model_name,
                model_version=current.version,
                model_alias=current.alias,
                customer_id=payload.customer_id,
                features=features_df.iloc[0].to_dict(),
                prediction=pred_label,
                risk_probability=proba,
                used_fallback_features=used_fallback,
                latency_ms=latency_ms,
            )
            telemetry.enqueue(event)

            return PredictionResponse(
                request_id=payload.request_id,
                customer_id=payload.customer_id,
                prediction=pred_label,
                risk_probability=round(proba, 6),
                model_name=cfg.mlflow_model_name,
                model_version=current.version,
                model_alias=current.alias,
                used_fallback_features=used_fallback,
                latency_ms=latency_ms,
            )
        except Exception as exc:
            INFERENCE_REQUESTS_TOTAL.labels(status="500", model_version=current.version).inc()
            logger.exception("Inference error for customer %s: %s", payload.customer_id, exc)
            raise HTTPException(status_code=500, detail="Internal scoring failure") from exc
        finally:
            correlation_id_ctx.reset(token)

    @app.get("/metrics")
    async def metrics() -> Response:
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app


app = create_app()

