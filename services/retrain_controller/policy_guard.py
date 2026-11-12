"""PostgreSQL/SQLite-backed Policy Guard preventing retraining storms and label starvation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Literal
from uuid import uuid4

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from mlops_common.config import PlatformSettings
from mlops_common.schemas import DriftAlertEvent

GuardDecisionType = Literal[
    "TRIGGERED",
    "SUPPRESSED_PERSISTENCE",
    "SUPPRESSED_IN_FLIGHT",
    "SUPPRESSED_COOLDOWN",
    "ABORTED_LABEL_STARVATION",
]


@dataclass(frozen=True)
class GuardEvaluation:
    """Deterministic decision returned by PolicyGuard.evaluate_alert."""

    decision: GuardDecisionType
    allowed: bool
    run_id: str | None
    reason: str
    consecutive_windows: int


class PolicyGuard:
    """Transactional state machine guarding continuous retraining triggers."""

    def __init__(self, state_db_uri: str, settings: PlatformSettings) -> None:
        self.engine: Engine = create_engine(state_db_uri, future=True)
        self.settings = settings
        self.ensure_schema()

    def ensure_schema(self) -> None:
        """Create policy state tables idempotently (supports isolated SQLite test DBs too)."""
        ddl = """
        CREATE TABLE IF NOT EXISTS drift_window_state (
            model_name TEXT PRIMARY KEY,
            consecutive_drift_count INTEGER NOT NULL DEFAULT 0,
            last_alert_id TEXT,
            last_drift_at TEXT,
            last_retrain_triggered_at TEXT,
            last_labeled_cutoff_at TEXT
        );
        CREATE TABLE IF NOT EXISTS retraining_runs (
            run_id TEXT PRIMARY KEY,
            model_name TEXT NOT NULL,
            trigger_alert_id TEXT NOT NULL,
            trigger_reason TEXT NOT NULL,
            status TEXT NOT NULL,
            execution_profile TEXT NOT NULL,
            started_at TEXT NOT NULL,
            finished_at TEXT,
            lease_expires_at TEXT NOT NULL,
            new_model_version TEXT,
            details TEXT NOT NULL DEFAULT '{}'
        );
        CREATE TABLE IF NOT EXISTS audit_events (
            event_id TEXT PRIMARY KEY,
            model_name TEXT NOT NULL,
            alert_id TEXT NOT NULL,
            decision TEXT NOT NULL,
            run_id TEXT,
            reason TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        """
        with self.engine.begin() as conn:
            for stmt in ddl.strip().split(";"):
                cleaned = stmt.strip()
                if cleaned:
                    conn.execute(text(cleaned))

    def evaluate_alert(
        self,
        alert: DriftAlertEvent,
        *,
        new_labeled_rows_available: int,
        now: datetime | None = None,
    ) -> GuardEvaluation:
        """Evaluate single-flight lock, cooldown, persistence, and label availability."""
        current_time = (now or datetime.now(UTC)).astimezone(UTC)
        now_iso = _to_iso(current_time)
        model_name = alert.model_name

        lock_clause = " FOR UPDATE" if self.engine.dialect.name == "postgresql" else ""
        with self.engine.begin() as conn:
            row = conn.execute(
                text(
                    "SELECT consecutive_drift_count, last_retrain_triggered_at "
                    f"FROM drift_window_state WHERE model_name = :model_name{lock_clause}"
                ),
                {"model_name": model_name},
            ).fetchone()

            if row is None:
                prev_consecutive = 0
                last_triggered: datetime | None = None
                conn.execute(
                    text(
                        "INSERT INTO drift_window_state "
                        "(model_name, consecutive_drift_count, last_alert_id, last_drift_at) "
                        "VALUES (:model_name, 0, :alert_id, :ts)"
                    ),
                    {"model_name": model_name, "alert_id": alert.alert_id, "ts": now_iso},
                )
            else:
                prev_consecutive = int(row[0])
                last_triggered = _coerce_utc(row[1])

            # 1. Single-Flight Lock (expire stale zombie leases first)
            conn.execute(
                text(
                    "UPDATE retraining_runs SET status = 'FAILED', finished_at = :now "
                    "WHERE model_name = :model_name AND status = 'RUNNING' "
                    "AND lease_expires_at <= :now"
                ),
                {"model_name": model_name, "now": now_iso},
            )
            active_run = conn.execute(
                text(
                    "SELECT run_id FROM retraining_runs "
                    "WHERE model_name = :model_name AND status = 'RUNNING' "
                    "AND lease_expires_at > :now LIMIT 1"
                ),
                {"model_name": model_name, "now": now_iso},
            ).fetchone()

            if active_run is not None:
                self._update_window_state(conn, model_name, 0, alert.alert_id, now_iso)
                reason = f"Active retraining run {active_run[0]} already holds single-flight lock."
                self._insert_audit(
                    conn,
                    model_name,
                    alert.alert_id,
                    "SUPPRESSED_IN_FLIGHT",
                    str(active_run[0]),
                    reason,
                    now_iso,
                )
                return GuardEvaluation(
                    decision="SUPPRESSED_IN_FLIGHT",
                    allowed=False,
                    run_id=str(active_run[0]),
                    reason=reason,
                    consecutive_windows=0,
                )

            # 2. Cooldown Gate
            if last_triggered is not None:
                cooldown_delta = timedelta(seconds=self.settings.retrain_cooldown_seconds)
                cooldown_until = last_triggered + cooldown_delta
                if current_time < cooldown_until:
                    self._update_window_state(conn, model_name, 0, alert.alert_id, now_iso)
                    remaining = int((cooldown_until - current_time).total_seconds())
                    reason = f"Cooldown active ({remaining}s remaining)."
                    self._insert_audit(
                        conn,
                        model_name,
                        alert.alert_id,
                        "SUPPRESSED_COOLDOWN",
                        None,
                        reason,
                        now_iso,
                    )
                    return GuardEvaluation(
                        decision="SUPPRESSED_COOLDOWN",
                        allowed=False,
                        run_id=None,
                        reason=reason,
                        consecutive_windows=0,
                    )

            # 3. Hysteresis / Persistence Gate
            consecutive = prev_consecutive + 1
            self._update_window_state(conn, model_name, consecutive, alert.alert_id, now_iso)
            if consecutive < self.settings.retrain_consecutive_windows:
                reason = (
                    f"Drift window {consecutive}/{self.settings.retrain_consecutive_windows}; "
                    "awaiting persistence confirmation."
                )
                self._insert_audit(
                    conn,
                    model_name,
                    alert.alert_id,
                    "SUPPRESSED_PERSISTENCE",
                    None,
                    reason,
                    now_iso,
                )
                return GuardEvaluation(
                    decision="SUPPRESSED_PERSISTENCE",
                    allowed=False,
                    run_id=None,
                    reason=reason,
                    consecutive_windows=consecutive,
                )

            # 4. Fresh Ground-Truth Labels Gate
            if new_labeled_rows_available < self.settings.retrain_min_new_labeled_rows:
                reason = (
                    f"Only {new_labeled_rows_available} new labeled rows available "
                    f"(minimum {self.settings.retrain_min_new_labeled_rows}); "
                    "avoiding stale retrain."
                )
                self._insert_audit(
                    conn,
                    model_name,
                    alert.alert_id,
                    "ABORTED_LABEL_STARVATION",
                    None,
                    reason,
                    now_iso,
                )
                return GuardEvaluation(
                    decision="ABORTED_LABEL_STARVATION",
                    allowed=False,
                    run_id=None,
                    reason=reason,
                    consecutive_windows=consecutive,
                )

            # 5. Acquire Lock & Allow Trigger
            run_id = f"retrain-{uuid4().hex[:12]}"
            lease_expires_iso = _to_iso(
                current_time + timedelta(seconds=self.settings.retrain_lock_ttl_seconds)
            )
            conn.execute(
                text(
                    "INSERT INTO retraining_runs "
                    "(run_id, model_name, trigger_alert_id, trigger_reason, status, "
                    "execution_profile, started_at, lease_expires_at) "
                    "VALUES (:run_id, :model_name, :alert_id, :reason, 'RUNNING', "
                    ":profile, :now, :lease)"
                ),
                {
                    "run_id": run_id,
                    "model_name": model_name,
                    "alert_id": alert.alert_id,
                    "reason": f"ks_drift_share={alert.drift_share:.2f}",
                    "profile": self.settings.execution_profile,
                    "now": now_iso,
                    "lease": lease_expires_iso,
                },
            )
            conn.execute(
                text(
                    "UPDATE drift_window_state "
                    "SET consecutive_drift_count = 0, last_retrain_triggered_at = :now "
                    "WHERE model_name = :model_name"
                ),
                {"now": now_iso, "model_name": model_name},
            )
            reason = f"Triggered retraining {run_id} after {consecutive} consecutive drift windows."
            self._insert_audit(
                conn, model_name, alert.alert_id, "TRIGGERED", run_id, reason, now_iso
            )
            return GuardEvaluation(
                decision="TRIGGERED",
                allowed=True,
                run_id=run_id,
                reason=reason,
                consecutive_windows=consecutive,
            )

    def mark_run_finished(
        self,
        *,
        run_id: str,
        status: Literal["COMPLETED_PROMOTED", "COMPLETED_REJECTED", "FAILED"],
        new_model_version: str | None = None,
        labeled_cutoff_at: datetime | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        """Finalize run record and optionally advance the labeled-data cutoff timestamp."""
        now_iso = _to_iso(datetime.now(UTC))
        with self.engine.begin() as conn:
            conn.execute(
                text(
                    "UPDATE retraining_runs "
                    "SET status = :status, finished_at = :now, "
                    "new_model_version = :ver, details = :details "
                    "WHERE run_id = :run_id"
                ),
                {
                    "status": status,
                    "now": now_iso,
                    "ver": new_model_version,
                    "details": json.dumps(details or {}, default=str),
                    "run_id": run_id,
                },
            )
            if labeled_cutoff_at is not None:
                conn.execute(
                    text(
                        "UPDATE drift_window_state "
                        "SET last_labeled_cutoff_at = :cutoff "
                        "WHERE model_name = ("
                        "SELECT model_name FROM retraining_runs WHERE run_id = :run_id)"
                    ),
                    {"cutoff": _to_iso(labeled_cutoff_at.astimezone(UTC)), "run_id": run_id},
                )

    def get_last_labeled_cutoff(self, model_name: str) -> datetime | None:
        """Fetch timestamp of newest labeled record included in previous training."""
        with self.engine.begin() as conn:
            row = conn.execute(
                text(
                    "SELECT last_labeled_cutoff_at FROM drift_window_state "
                    "WHERE model_name = :model_name"
                ),
                {"model_name": model_name},
            ).fetchone()
        return _coerce_utc(row[0]) if row and row[0] is not None else None

    @staticmethod
    def _update_window_state(
        conn: Any,
        model_name: str,
        consecutive: int,
        alert_id: str,
        now_iso: str,
    ) -> None:
        conn.execute(
            text(
                "UPDATE drift_window_state "
                "SET consecutive_drift_count = :cnt, last_alert_id = :alert_id, "
                "last_drift_at = :ts WHERE model_name = :model_name"
            ),
            {"cnt": consecutive, "alert_id": alert_id, "ts": now_iso, "model_name": model_name},
        )

    @staticmethod
    def _insert_audit(
        conn: Any,
        model_name: str,
        alert_id: str,
        decision: str,
        run_id: str | None,
        reason: str,
        now_iso: str,
    ) -> None:
        conn.execute(
            text(
                "INSERT INTO audit_events "
                "(event_id, model_name, alert_id, decision, run_id, reason, created_at) "
                "VALUES (:eid, :model_name, :alert_id, :decision, :run_id, :reason, :ts)"
            ),
            {
                "eid": str(uuid4()),
                "model_name": model_name,
                "alert_id": alert_id,
                "decision": decision,
                "run_id": run_id,
                "reason": reason,
                "ts": now_iso,
            },
        )


def _to_iso(dt: datetime) -> str:
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%f+00:00")


def _coerce_utc(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, str):
        parsed = datetime.fromisoformat(value)
        return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)
    if isinstance(value, datetime):
        return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)
    return None
