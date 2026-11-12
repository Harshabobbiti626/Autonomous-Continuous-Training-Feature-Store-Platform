"""Fault-tolerance primitives: exponential backoff with jitter and circuit breaker."""

from __future__ import annotations

import random
import threading
import time
from collections.abc import Callable
from typing import Literal

from mlops_common.logging import get_logger

logger = get_logger(__name__)

CircuitState = Literal["closed", "open", "half_open"]


class CircuitBreakerOpenError(RuntimeError):
    """Raised when a dependency call is short-circuited due to open breaker state."""


def retry_with_backoff[TResult](
    operation: Callable[[], TResult],
    *,
    max_attempts: int = 3,
    base_delay_seconds: float = 0.25,
    max_delay_seconds: float = 4.0,
    retry_on: tuple[type[BaseException], ...] = (Exception,),
    sleep_fn: Callable[[float], None] = time.sleep,
    operation_name: str = "operation",
) -> TResult:
    """Execute operation with bounded exponential backoff and full jitter."""
    attempts = max(1, max_attempts)
    last_exc: BaseException | None = None

    for attempt in range(attempts):
        try:
            return operation()
        except retry_on as exc:
            last_exc = exc
            if attempt >= attempts - 1:
                break
            cap = min(max_delay_seconds, base_delay_seconds * (2**attempt))
            delay = random.uniform(0.0, cap)
            logger.warning(
                "%s failed (attempt %d/%d): %s; retrying in %.2fs",
                operation_name,
                attempt + 1,
                attempts,
                exc,
                delay,
            )
            sleep_fn(delay)

    assert last_exc is not None
    raise last_exc


class CircuitBreaker:
    """Thread-safe closed/open/half-open circuit breaker protecting external I/O."""

    def __init__(
        self,
        *,
        name: str,
        failure_threshold: int = 5,
        recovery_timeout_seconds: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.name = name
        self.failure_threshold = max(1, failure_threshold)
        self.recovery_timeout_seconds = max(0.1, recovery_timeout_seconds)
        self._clock = clock
        self._lock = threading.RLock()
        self._state: CircuitState = "closed"
        self._consecutive_failures = 0
        self._opened_at: float | None = None

    @property
    def state(self) -> CircuitState:
        """Return effective circuit state, promoting open -> half_open after cooldown."""
        with self._lock:
            if (
                self._state == "open"
                and self._opened_at is not None
                and (self._clock() - self._opened_at) >= self.recovery_timeout_seconds
            ):
                self._state = "half_open"
            return self._state

    def allow_request(self) -> bool:
        """Return True if a call should be attempted against the downstream service."""
        current = self.state
        return current in ("closed", "half_open")

    def record_success(self) -> None:
        """Reset failure tracking and close the circuit."""
        with self._lock:
            prev = self._state
            self._consecutive_failures = 0
            self._opened_at = None
            self._state = "closed"
            if prev != "closed":
                logger.info("Circuit breaker '%s' recovered (%s -> closed)", self.name, prev)

    def record_failure(self) -> None:
        """Track consecutive failure and open the circuit once threshold is reached."""
        with self._lock:
            self._consecutive_failures += 1
            if self._state == "half_open" or self._consecutive_failures >= self.failure_threshold:
                prev = self._state
                self._state = "open"
                self._opened_at = self._clock()
                if prev != "open":
                    logger.warning(
                        "Circuit breaker '%s' tripped (%s -> open) after %d failures",
                        self.name,
                        prev,
                        self._consecutive_failures,
                    )

    def call[TResult](self, operation: Callable[[], TResult]) -> TResult:
        """Invoke operation if circuit permits, updating state atomically."""
        if not self.allow_request():
            raise CircuitBreakerOpenError(f"Circuit breaker '{self.name}' is open")
        try:
            result = operation()
        except Exception:
            self.record_failure()
            raise
        self.record_success()
        return result
