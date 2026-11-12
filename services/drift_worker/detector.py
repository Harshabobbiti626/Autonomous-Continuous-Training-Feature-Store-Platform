"""Evidently AI 0.7+ DataDriftPreset (KS) combined with effect-size anti-noise guard."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset
from scipy.stats import ks_2samp

from mlops_common.config import PlatformSettings
from mlops_common.schemas import CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERICAL_FEATURES


@dataclass(frozen=True)
class DriftEvaluationResult:
    """Structured output of a Kolmogorov-Smirnov + effect-size drift evaluation."""

    drift_detected: bool
    drift_share: float
    drifted_columns: list[str]
    total_features_count: int
    ks_pvalues: dict[str, float]
    effect_sizes: dict[str, float]
    html_report: str
    report_dict: dict[str, Any]


class KSDriftDetector:
    """Evaluates covariate shift with Evidently KS tests and effect-size filtering."""

    def __init__(self, settings: PlatformSettings) -> None:
        self.settings = settings

    def evaluate(
        self,
        *,
        reference_df: pd.DataFrame,
        current_df: pd.DataFrame,
    ) -> DriftEvaluationResult:
        """Compare current production window against active @champion reference features."""
        cols = [c for c in FEATURE_COLUMNS if c in reference_df.columns and c in current_df.columns]
        if not cols:
            raise ValueError("No overlapping feature columns between reference and current data.")

        max_n = self.settings.drift_max_ks_samples
        ref_sample = (
            reference_df[cols].sample(n=max_n, random_state=42)
            if len(reference_df) > max_n
            else reference_df[cols].copy()
        )
        cur_sample = (
            current_df[cols].tail(max_n).copy()
            if len(current_df) > max_n
            else current_df[cols].copy()
        )

        # Ensure deterministic dtypes for numerical & categorical columns
        numeric_cols = [c for c in cols if c not in CATEGORICAL_FEATURES]
        for col in numeric_cols:
            ref_sample[col] = pd.to_numeric(ref_sample[col], errors="coerce")
            cur_sample[col] = pd.to_numeric(cur_sample[col], errors="coerce")
        for col in CATEGORICAL_FEATURES:
            if col in cols:
                ref_sample[col] = ref_sample[col].astype(str)
                cur_sample[col] = cur_sample[col].astype(str)

        report = Report(
            [
                DataDriftPreset(
                    num_method="ks",
                    num_threshold=self.settings.drift_ks_pvalue_threshold,
                    cat_method="psi",
                    cat_threshold=0.2,
                    drift_share=self.settings.drift_feature_share_threshold,
                )
            ]
        )
        snapshot = report.run(current_data=cur_sample, reference_data=ref_sample)
        report_dict = snapshot.dict()
        html_report = snapshot.get_html_str(as_iframe=False)

        ks_pvalues: dict[str, float] = {}
        effect_sizes: dict[str, float] = {}
        drifted_columns: list[str] = []

        # Extract Evidently ValueDrift scores per column
        evidently_scores: dict[str, float] = {}
        for metric in report_dict.get("metrics", []):
            config = metric.get("config", {})
            if config.get("type") == "evidently:metric_v2:ValueDrift":
                col_name = config.get("column")
                val = metric.get("value")
                if col_name is not None and val is not None:
                    evidently_scores[str(col_name)] = float(val)

        # Combine KS p-value with two-sample KS D-statistic effect size on numericals
        for col in cols:
            if col in NUMERICAL_FEATURES or col in numeric_cols:
                ref_vals = ref_sample[col].dropna().to_numpy()
                cur_vals = cur_sample[col].dropna().to_numpy()
                if len(ref_vals) == 0 or len(cur_vals) == 0:
                    continue
                ks_res = ks_2samp(ref_vals, cur_vals)
                p_val = evidently_scores.get(col, float(ks_res.pvalue))
                d_stat = float(ks_res.statistic)
                ks_pvalues[col] = round(p_val, 8)
                effect_sizes[col] = round(d_stat, 6)

                if (
                    p_val < self.settings.drift_ks_pvalue_threshold
                    and d_stat >= self.settings.drift_effect_size_threshold
                ):
                    drifted_columns.append(col)
            else:
                psi_val = evidently_scores.get(col, 0.0)
                effect_sizes[col] = round(psi_val, 6)
                if psi_val >= 0.2:
                    drifted_columns.append(col)

        drift_share = len(drifted_columns) / max(len(cols), 1)
        drift_detected = drift_share >= self.settings.drift_feature_share_threshold

        return DriftEvaluationResult(
            drift_detected=drift_detected,
            drift_share=round(drift_share, 4),
            drifted_columns=drifted_columns,
            total_features_count=len(cols),
            ks_pvalues=ks_pvalues,
            effect_sizes=effect_sizes,
            html_report=html_report,
            report_dict=report_dict,
        )

