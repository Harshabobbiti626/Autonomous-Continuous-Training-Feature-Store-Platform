"""Feast online feature client with deterministic cold-start fallback handling."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd

from mlops_common.config import PlatformSettings
from mlops_common.feast_factory import get_feature_store
from mlops_common.logging import get_logger
from mlops_common.resilience import CircuitBreaker, CircuitBreakerOpenError
from mlops_common.schemas import DEFAULT_FEATURE_FALLBACKS, FEATURE_COLUMNS
from services.inference.app.metrics import (
    FEAST_CIRCUIT_ERRORS_TOTAL,
    FEAST_ONLINE_FALLBACK_TOTAL,
    FEAST_ONLINE_LATENCY_SECONDS,
)

logger = get_logger(__name__)


class OnlineFeatureClient:
    """Fetches online features from Feast Redis and safely handles missing entity keys."""

    def __init__(
        self,
        settings: PlatformSettings,
        local_test_dir: Path | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.settings = settings
        self.store = get_feature_store(settings=settings, local_test_dir=local_test_dir)
        self.feature_service = self.store.get_feature_service(settings.feast_feature_service)
        self.circuit_breaker = CircuitBreaker(
            name="feast-redis",
            failure_threshold=settings.redis_circuit_breaker_threshold,
            recovery_timeout_seconds=settings.redis_circuit_breaker_cooldown_seconds,
            clock=clock,
        )

    def fetch_features(
        self,
        *,
        customer_id: str,
        requested_loan_amount: float,
    ) -> tuple[pd.DataFrame, bool]:
        """Return a 1-row feature DataFrame aligned to FEATURE_COLUMNS and fallback flag."""
        started = time.perf_counter()
        raw_response: dict[str, Any] = {}
        try:
            raw_response = self.circuit_breaker.call(
                lambda: self.store.get_online_features(
                    features=self.feature_service,
                    entity_rows=[
                        {
                            "customer_id": customer_id,
                            "requested_loan_amount": float(requested_loan_amount),
                        }
                    ],
                ).to_dict()
            )
        except CircuitBreakerOpenError as exc:
            FEAST_CIRCUIT_ERRORS_TOTAL.inc()
            logger.warning("Feast Redis circuit open for customer %s: %s", customer_id, exc)
        except Exception as exc:
            FEAST_CIRCUIT_ERRORS_TOTAL.inc()
            logger.warning(
                "Feast online store lookup failed for customer %s; degrading to fallbacks: %s",
                customer_id,
                exc,
            )
        finally:
            FEAST_ONLINE_LATENCY_SECONDS.observe(time.perf_counter() - started)

        used_fallback = False
        row: dict[str, Any] = {"requested_loan_amount": float(requested_loan_amount)}

        for feature_name, default_val in DEFAULT_FEATURE_FALLBACKS.items():
            values = raw_response.get(feature_name)
            val = values[0] if isinstance(values, list) and values else None
            if val is None or pd.isna(val):
                used_fallback = True
                FEAST_ONLINE_FALLBACK_TOTAL.labels(feature_name=feature_name).inc()
                row[feature_name] = default_val
            else:
                row[feature_name] = val

        odfv_vals = raw_response.get("loan_to_avg_tx_ratio")
        odfv_val = odfv_vals[0] if isinstance(odfv_vals, list) and odfv_vals else None
        if used_fallback or odfv_val is None or pd.isna(odfv_val):
            avg_tx = max(float(row["avg_tx_amount_30d"]), 1.0)
            row["loan_to_avg_tx_ratio"] = float(requested_loan_amount) / avg_tx
        else:
            row["loan_to_avg_tx_ratio"] = float(odfv_val)

        ordered = {col: row[col] for col in FEATURE_COLUMNS}
        return pd.DataFrame([ordered]), used_fallback

