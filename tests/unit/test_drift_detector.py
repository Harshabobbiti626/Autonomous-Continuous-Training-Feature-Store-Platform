"""Unit tests for Evidently AI 0.7+ KS drift detector and effect-size filtering."""

from __future__ import annotations

from data_sim.generate_historical import generate_credit_risk_dataset
from mlops_common.config import PlatformSettings
from mlops_common.schemas import FEATURE_COLUMNS
from services.drift_worker.detector import KSDriftDetector


def _add_derived(df):
    out = df.copy()
    out["loan_to_avg_tx_ratio"] = out["requested_loan_amount"] / out["avg_tx_amount_30d"].clip(
        lower=1.0
    )
    return out[list(FEATURE_COLUMNS)]


def test_ks_detector_distinguishes_baseline_vs_shifted_traffic() -> None:
    settings = PlatformSettings(
        drift_ks_pvalue_threshold=0.05,
        drift_effect_size_threshold=0.10,
        drift_feature_share_threshold=0.30,
    )
    detector = KSDriftDetector(settings)

    ref_df = _add_derived(
        generate_credit_risk_dataset(
            num_customers=100, snapshots_per_customer=4, mode="baseline", seed=1
        )
    )
    same_regime_df = _add_derived(
        generate_credit_risk_dataset(
            num_customers=100, snapshots_per_customer=4, mode="baseline", seed=2
        )
    )
    shifted_df = _add_derived(
        generate_credit_risk_dataset(
            num_customers=100, snapshots_per_customer=4, mode="shifted", seed=3
        )
    )

    no_drift = detector.evaluate(reference_df=ref_df, current_df=same_regime_df)
    assert no_drift.drift_detected is False
    assert no_drift.drift_share < 0.30
    assert "<html" in no_drift.html_report.lower()

    drifted = detector.evaluate(reference_df=ref_df, current_df=shifted_df)
    assert drifted.drift_detected is True
    assert drifted.drift_share >= 0.30
    assert "credit_utilization_ratio" in drifted.drifted_columns
    assert drifted.ks_pvalues["credit_utilization_ratio"] < 0.05
    assert drifted.effect_sizes["credit_utilization_ratio"] >= 0.10

