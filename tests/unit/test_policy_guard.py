"""Unit tests for the Retraining Policy Guard state machine."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

from mlops_common.config import PlatformSettings
from mlops_common.schemas import DriftAlertEvent
from services.retrain_controller.policy_guard import PolicyGuard


def _sample_alert(idx: int) -> DriftAlertEvent:
    return DriftAlertEvent(
        alert_id=f"alert-{idx}",
        model_name="credit_risk_scorer",
        champion_version="1",
        window_size=300,
        drifted_features_count=4,
        total_features_count=9,
        drift_share=0.44,
        drifted_columns=["avg_tx_amount_30d", "credit_utilization_ratio"],
        ks_pvalues={"avg_tx_amount_30d": 0.001, "credit_utilization_ratio": 0.002},
        effect_sizes={"avg_tx_amount_30d": 0.25, "credit_utilization_ratio": 0.31},
    )


def test_policy_guard_persistence_lock_cooldown_and_label_starvation(tmp_path: Path) -> None:
    db_uri = f"sqlite:///{(tmp_path / 'state.db').as_posix()}"
    settings = PlatformSettings(
        retrain_consecutive_windows=2,
        retrain_cooldown_seconds=300,
        retrain_lock_ttl_seconds=1800,
        retrain_min_new_labeled_rows=100,
    )
    guard = PolicyGuard(state_db_uri=db_uri, settings=settings)
    t0 = datetime(2026, 11, 1, 10, 0, tzinfo=UTC)

    # 1. First drift window awaits persistence
    d1 = guard.evaluate_alert(_sample_alert(1), new_labeled_rows_available=250, now=t0)
    assert d1.allowed is False
    assert d1.decision == "SUPPRESSED_PERSISTENCE"

    # 2. Second window blocked if insufficient new ground-truth labels arrived
    d2_starved = guard.evaluate_alert(
        _sample_alert(2), new_labeled_rows_available=10, now=t0 + timedelta(seconds=30)
    )
    assert d2_starved.allowed is False
    assert d2_starved.decision == "ABORTED_LABEL_STARVATION"

    # 3. With fresh labels, persistence satisfied -> TRIGGERED + single-flight lock acquired
    d3 = guard.evaluate_alert(
        _sample_alert(3), new_labeled_rows_available=250, now=t0 + timedelta(seconds=60)
    )
    assert d3.allowed is True
    assert d3.decision == "TRIGGERED"
    assert d3.run_id is not None

    # 4. Subsequent alerts while lock held -> SUPPRESSED_IN_FLIGHT
    d4_locked = guard.evaluate_alert(
        _sample_alert(4), new_labeled_rows_available=250, now=t0 + timedelta(seconds=90)
    )
    assert d4_locked.allowed is False
    assert d4_locked.decision == "SUPPRESSED_IN_FLIGHT"

    # 5. Finish run; alert inside cooldown window -> SUPPRESSED_COOLDOWN
    guard.mark_run_finished(run_id=d3.run_id, status="COMPLETED_PROMOTED", new_model_version="2")
    d5_cooldown = guard.evaluate_alert(
        _sample_alert(5), new_labeled_rows_available=250, now=t0 + timedelta(seconds=180)
    )
    assert d5_cooldown.allowed is False
    assert d5_cooldown.decision == "SUPPRESSED_COOLDOWN"

    # 6. After cooldown + persistence (2 windows) -> TRIGGERED again
    d6_persist = guard.evaluate_alert(
        _sample_alert(6), new_labeled_rows_available=250, now=t0 + timedelta(seconds=400)
    )
    assert d6_persist.allowed is False
    assert d6_persist.decision == "SUPPRESSED_PERSISTENCE"

    d7_triggered = guard.evaluate_alert(
        _sample_alert(7), new_labeled_rows_available=250, now=t0 + timedelta(seconds=420)
    )
    assert d7_triggered.allowed is True
    assert d7_triggered.decision == "TRIGGERED"

