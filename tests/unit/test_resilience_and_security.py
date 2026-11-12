"""Unit tests for API security, RFC 7807 errors, circuit breakers, and retry resilience."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from mlflow.exceptions import MlflowException
from sklearn.dummy import DummyClassifier

from mlops_common.config import PlatformSettings
from mlops_common.feast_factory import get_feature_store
from mlops_common.resilience import CircuitBreaker, CircuitBreakerOpenError, retry_with_backoff
from mlops_common.schemas import DEFAULT_FEATURE_FALLBACKS
from services.inference.app.feast_client import OnlineFeatureClient
from services.inference.app.main import create_app
from services.inference.app.model_loader import AtomicModelHolder
from services.retrain_controller.kfp_dispatcher import notify_inference_reload


class _FakeClock:
    def __init__(self, initial: float = 100.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _NoOpTelemetry:
    @property
    def queue_depth(self) -> int:
        return 0

    def enqueue(self, _: Any) -> bool:
        return True


def test_retry_with_backoff_succeeds_and_exhausts() -> None:
    sleeps: list[float] = []
    attempts = 0

    def _flaky() -> str:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise OSError("transient connection reset")
        return "ok"

    result = retry_with_backoff(
        _flaky,
        max_attempts=4,
        base_delay_seconds=0.1,
        max_delay_seconds=0.5,
        retry_on=(OSError,),
        sleep_fn=sleeps.append,
        operation_name="flaky_op",
    )
    assert result == "ok"
    assert attempts == 3
    assert len(sleeps) == 2

    with pytest.raises(ValueError, match="permanent"):
        retry_with_backoff(
            lambda: (_ for _ in ()).throw(ValueError("permanent")),
            max_attempts=2,
            retry_on=(ValueError,),
            sleep_fn=sleeps.append,
        )


def test_circuit_breaker_lifecycle_and_recovery() -> None:
    clock = _FakeClock()
    breaker = CircuitBreaker(
        name="redis-test",
        failure_threshold=2,
        recovery_timeout_seconds=10.0,
        clock=clock,
    )
    assert breaker.state == "closed"

    for _ in range(2):
        with pytest.raises(RuntimeError):
            breaker.call(lambda: (_ for _ in ()).throw(RuntimeError("redis down")))

    assert breaker.state == "open"
    with pytest.raises(CircuitBreakerOpenError):
        breaker.call(lambda: "should-not-run")

    clock.advance(11.0)
    assert breaker.state == "half_open"
    assert breaker.call(lambda: "recovered") == "recovered"
    assert breaker.state == "closed"


def test_feast_client_degrades_gracefully_when_redis_fails(tmp_path: Path) -> None:
    from datetime import UTC, datetime

    import pandas as pd

    from feature_repo.feature_views import build_feature_definitions

    t0 = datetime(2026, 10, 10, 12, 0, tzinfo=UTC)
    parquet_path = tmp_path / "features.parquet"
    pd.DataFrame(
        [
            {
                "customer_id": "cust_1",
                "event_timestamp": pd.Timestamp(t0),
                "created_timestamp": pd.Timestamp(t0),
                "tx_count_7d": 5,
                "tx_amount_sum_30d": 1000.0,
                "avg_tx_amount_30d": 200.0,
                "credit_utilization_ratio": 0.30,
                "days_since_last_delinquency": 300,
                "debt_to_income_ratio": 0.25,
                "account_tier": "standard",
            }
        ]
    ).to_parquet(parquet_path, index=False)

    settings = PlatformSettings(
        redis_circuit_breaker_threshold=2,
        redis_circuit_breaker_cooldown_seconds=60.0,
    )
    feast_dir = tmp_path / "feast"
    store = get_feature_store(settings, local_test_dir=feast_dir)
    store.apply(list(build_feature_definitions(parquet_path=str(parquet_path))))

    clock = _FakeClock()
    client = OnlineFeatureClient(settings, local_test_dir=feast_dir, clock=clock)

    calls = 0

    def _broken_online(**_: Any) -> Any:
        nonlocal calls
        calls += 1
        raise ConnectionError("redis socket closed")

    client.store.get_online_features = _broken_online  # type: ignore[method-assign]

    for _ in range(3):
        df, used_fallback = client.fetch_features(
            customer_id="cust_1",
            requested_loan_amount=2400.0,
        )
        assert used_fallback is True
        assert df.iloc[0]["account_tier"] == DEFAULT_FEATURE_FALLBACKS["account_tier"]
        assert float(df.iloc[0]["loan_to_avg_tx_ratio"]) == pytest.approx(10.0)

    # Threshold is 2 -> 3rd attempt short-circuited cleanly without invoking Redis again
    assert calls == 2
    assert client.circuit_breaker.state == "open"


def test_model_loader_preserves_champion_on_load_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = PlatformSettings(
        mlflow_tracking_uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
        http_retry_max_attempts=2,
    )
    holder = AtomicModelHolder(settings)

    m1 = DummyClassifier(strategy="constant", constant=0)
    m1.fit([[0.0], [1.0]], [0, 1])

    holder._client.get_model_version_by_alias = (  # type: ignore[method-assign]
        lambda **_: SimpleNamespace(version="1")
    )
    import services.inference.app.model_loader as ml_mod

    monkeypatch.setattr(ml_mod.mlflow.sklearn, "load_model", lambda *_: m1)
    assert holder.refresh_if_needed(force=True) is True
    assert holder.current is not None
    assert holder.current.version == "1"

    # Simulate transient MLflow artifact download failure for v2: must keep v1 active
    holder._client.get_model_version_by_alias = (  # type: ignore[method-assign]
        lambda **_: SimpleNamespace(version="2")
    )

    def _failing_load(*_: Any) -> Any:
        raise MlflowException("artifact store timeout")

    monkeypatch.setattr(ml_mod.mlflow.sklearn, "load_model", _failing_load)
    assert holder.refresh_if_needed(force=False) is False
    assert holder.current is not None
    assert holder.current.version == "1"


def test_fastapi_rfc7807_correlation_tracing_and_bearer_auth(tmp_path: Path) -> None:
    settings = PlatformSettings(
        mlflow_tracking_uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
        api_admin_token="adm-secret-token",
        api_inference_token="inf-secret-token",
    )

    class _FakeFeatureClient:
        circuit_breaker = CircuitBreaker(name="fake-feast")

        def fetch_features(
            self, *, customer_id: str, requested_loan_amount: float
        ) -> tuple[Any, bool]:
            import pandas as pd

            from mlops_common.schemas import FEATURE_COLUMNS

            row = {
                "tx_count_7d": 5,
                "tx_amount_sum_30d": 1200.0,
                "avg_tx_amount_30d": 240.0,
                "credit_utilization_ratio": 0.35,
                "days_since_last_delinquency": 365,
                "debt_to_income_ratio": 0.30,
                "account_tier": "standard",
                "requested_loan_amount": requested_loan_amount,
                "loan_to_avg_tx_ratio": requested_loan_amount / 240.0,
            }
            return pd.DataFrame([{c: row[c] for c in FEATURE_COLUMNS}]), False

    app = create_app(
        settings=settings,
        enable_background_tasks=False,
        feature_client=_FakeFeatureClient(),  # type: ignore[arg-type]
        telemetry_producer=_NoOpTelemetry(),
    )

    with TestClient(app) as client:
        # 1. Missing bearer token on /predict returns 401 RFC 7807 + X-Request-ID
        unauth = client.post(
            "/predict",
            headers={"X-Request-ID": "trace-401"},
            json={"customer_id": "c1", "requested_loan_amount": 1000.0},
        )
        assert unauth.status_code == 401
        assert unauth.headers["content-type"].startswith("application/problem+json")
        assert unauth.headers["www-authenticate"] == "Bearer"
        assert unauth.headers["x-request-id"] == "trace-401"
        assert "x-process-time-ms" in unauth.headers
        assert unauth.json()["status"] == 401

        # 2. Validation error with valid bearer token returns 422 RFC 7807
        invalid = client.post(
            "/predict",
            headers={"Authorization": "Bearer inf-secret-token"},
            json={"customer_id": "", "requested_loan_amount": -5.0},
        )
        assert invalid.status_code == 422
        assert invalid.json()["title"] == "Unprocessable Entity"

        # 3. Cold-start (no champion loaded) returns 503 RFC 7807
        cold = client.post(
            "/predict",
            headers={"Authorization": "Bearer inf-secret-token"},
            json={"customer_id": "c1", "requested_loan_amount": 1000.0},
        )
        assert cold.status_code == 503
        assert cold.json()["status"] == 503

        # 4. Inject model -> /ready reports circuit state + queue depth & /predict succeeds
        dummy = DummyClassifier(strategy="constant", constant=1)
        dummy.fit([[0.0], [1.0]], [0, 1])
        app.state.model_holder.set_model_for_test(dummy, version="3")

        ready = client.get("/ready")
        assert ready.status_code == 200
        assert ready.json()["feast_circuit_state"] == "closed"
        assert ready.json()["telemetry_queue_depth"] == 0

        ok = client.post(
            "/predict",
            headers={
                "Authorization": "Bearer inf-secret-token",
                "X-Request-ID": "trace-ok-200",
            },
            json={"customer_id": "c1", "requested_loan_amount": 1000.0},
        )
        assert ok.status_code == 200
        assert ok.headers["x-request-id"] == "trace-ok-200"

        # 5. /admin/reload enforces admin bearer token
        bad_admin = client.post(
            "/admin/reload",
            headers={"Authorization": "Bearer wrong-token"},
        )
        assert bad_admin.status_code == 401

        good_admin = client.post(
            "/admin/reload",
            headers={"Authorization": "Bearer adm-secret-token"},
        )
        assert good_admin.status_code == 200
        assert good_admin.json()["model_version"] == "3"


def test_notify_inference_reload_retries_and_sends_bearer_auth() -> None:
    attempts = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        assert request.headers.get("authorization") == "Bearer adm-secret"
        if attempts < 3:
            return httpx.Response(503, json={"detail": "restarting"})
        return httpx.Response(200, json={"reloaded": True, "model_version": "4"})

    settings = PlatformSettings(
        api_admin_token="adm-secret",
        http_retry_max_attempts=3,
    )
    resp = notify_inference_reload(
        settings=settings,
        inference_reload_url="http://inference-api:8000/admin/reload",
        transport=httpx.MockTransport(_handler),
    )
    assert resp.status_code == 200
    assert attempts == 3

