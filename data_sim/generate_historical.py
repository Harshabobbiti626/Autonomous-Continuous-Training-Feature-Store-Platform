"""Synthetic Credit Risk dataset generator for Feast offline Parquet & Postgres warehouse."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from sqlalchemy import create_engine

from mlops_common.config import PlatformSettings, get_settings
from mlops_common.storage import S3StorageClient


def generate_credit_risk_dataset(
    *,
    num_customers: int = 500,
    snapshots_per_customer: int = 6,
    start_time: datetime | None = None,
    mode: Literal["baseline", "shifted"] = "baseline",
    seed: int = 42,
) -> pd.DataFrame:
    """Generate deterministic temporal credit-risk feature and label records.

    In 'shifted' mode, covariate distributions shift upward for utilization, transaction
    amounts, and debt-to-income ratio while preserving realistic non-linear risk labels.
    """
    rng = np.random.default_rng(seed)
    base_time = start_time or (datetime.now(UTC) - timedelta(days=21))

    tiers = np.array(["basic", "standard", "gold", "platinum"])
    tier_probs = [0.25, 0.45, 0.20, 0.10] if mode == "baseline" else [0.35, 0.40, 0.18, 0.07]

    rows: list[dict[str, object]] = []
    for cust_idx in range(num_customers):
        customer_id = f"cust_{cust_idx:05d}"
        base_tier = str(rng.choice(tiers, p=tier_probs))
        dti_mean = 0.28 if mode == "baseline" else 0.46
        base_dti = float(np.clip(rng.normal(dti_mean, 0.10), 0.05, 0.95))

        for snap_idx in range(snapshots_per_customer):
            event_ts = base_time + timedelta(days=snap_idx * 3, hours=int(rng.integers(0, 12)))
            created_ts = event_ts + timedelta(minutes=15)

            if mode == "baseline":
                tx_count = int(rng.poisson(lam=8))
                avg_tx = float(np.clip(rng.lognormal(mean=5.1, sigma=0.45), 25.0, 2500.0))
                util = float(np.clip(rng.beta(a=2.2, b=4.5), 0.02, 0.99))
                delinq_days = int(rng.integers(60, 720))
                loan_amt = float(np.clip(rng.lognormal(mean=8.2, sigma=0.6), 500.0, 50_000.0))
            else:
                tx_count = int(rng.poisson(lam=14))
                avg_tx = float(np.clip(rng.lognormal(mean=5.75, sigma=0.50), 40.0, 5000.0))
                util = float(np.clip(rng.beta(a=4.8, b=2.3), 0.05, 0.99))
                delinq_days = int(rng.integers(5, 360))
                loan_amt = float(np.clip(rng.lognormal(mean=8.85, sigma=0.65), 800.0, 80_000.0))

            tx_sum_30d = round(avg_tx * max(tx_count, 1) * float(rng.uniform(2.5, 4.2)), 2)
            dti = float(np.clip(base_dti + rng.normal(0.0, 0.04), 0.05, 0.98))

            tier_penalties = {"basic": 0.45, "standard": 0.15, "gold": -0.25, "platinum": -0.55}
            tier_penalty = tier_penalties[base_tier]
            loan_ratio = loan_amt / max(avg_tx, 1.0)
            logit = (
                -2.1
                + 2.4 * util
                + 1.9 * dti
                + 0.03 * min(loan_ratio, 80.0)
                - 0.0025 * delinq_days
                + tier_penalty
                + float(rng.normal(0.0, 0.35))
            )
            prob = 1.0 / (1.0 + np.exp(-logit))
            is_default = int(rng.random() < prob)

            rows.append(
                {
                    "customer_id": customer_id,
                    "event_timestamp": pd.Timestamp(event_ts),
                    "created_timestamp": pd.Timestamp(created_ts),
                    "tx_count_7d": tx_count,
                    "tx_amount_sum_30d": tx_sum_30d,
                    "avg_tx_amount_30d": round(avg_tx, 2),
                    "credit_utilization_ratio": round(util, 4),
                    "days_since_last_delinquency": delinq_days,
                    "debt_to_income_ratio": round(dti, 4),
                    "account_tier": base_tier,
                    "requested_loan_amount": round(loan_amt, 2),
                    "is_default": is_default,
                }
            )

    df = pd.DataFrame(rows).sort_values(["event_timestamp", "customer_id"]).reset_index(drop=True)
    return df


def save_and_publish_dataset(
    df: pd.DataFrame,
    *,
    output_path: Path,
    settings: PlatformSettings,
    upload_minio: bool = True,
    write_postgres: bool = False,
    append: bool = False,
) -> Path:
    """Persist Parquet locally and optionally sync to MinIO offline store and Postgres warehouse."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if append and output_path.exists():
        existing = pd.read_parquet(output_path)
        df = (
            pd.concat([existing, df], ignore_index=True)
            .drop_duplicates(subset=["customer_id", "event_timestamp"], keep="last")
            .sort_values(["event_timestamp", "customer_id"])
            .reset_index(drop=True)
        )
    df.to_parquet(output_path, index=False, engine="pyarrow")

    if upload_minio:
        s3 = S3StorageClient(settings)
        s3.ensure_buckets(
            [
                settings.s3_bucket_feast,
                settings.s3_bucket_dvc,
                settings.s3_bucket_mlflow,
                settings.s3_bucket_drift,
            ]
        )
        s3.put_parquet(df, settings.s3_bucket_feast, "features/customer_risk_features.parquet")

    if write_postgres:
        engine = create_engine(settings.warehouse_db_uri)
        if_exists = "append" if append else "replace"
        df.to_sql("customer_risk_features", engine, if_exists=if_exists, index=False)

    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate historical credit risk features.")
    parser.add_argument("--mode", choices=["baseline", "shifted"], default="baseline")
    parser.add_argument("--customers", type=int, default=500)
    parser.add_argument("--snapshots", type=int, default=6)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/customer_risk_features.parquet"),
    )
    parser.add_argument("--no-minio", action="store_true")
    parser.add_argument("--write-postgres", action="store_true")
    parser.add_argument("--append", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    settings = get_settings()
    start_time = (
        datetime.now(UTC) - timedelta(days=2)
        if args.mode == "shifted"
        else datetime.now(UTC) - timedelta(days=25)
    )
    df = generate_credit_risk_dataset(
        num_customers=args.customers,
        snapshots_per_customer=args.snapshots,
        start_time=start_time,
        mode=args.mode,
        seed=args.seed,
    )
    out = save_and_publish_dataset(
        df,
        output_path=args.output,
        settings=settings,
        upload_minio=not args.no_minio,
        write_postgres=args.write_postgres,
        append=args.append,
    )
    print(f"Generated {len(df)} rows ({args.mode}) -> {out}")


if __name__ == "__main__":
    main()

