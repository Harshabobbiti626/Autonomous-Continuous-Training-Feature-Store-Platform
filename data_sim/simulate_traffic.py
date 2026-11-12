"""Simulates normal or drifted live inference traffic against FastAPI + Feast Redis."""

from __future__ import annotations

import argparse
import time
from datetime import UTC, datetime

import httpx
import numpy as np
import pandas as pd

from mlops_common.config import get_settings
from mlops_common.feast_factory import get_feature_store
from mlops_common.schemas import ENTITY_KEY, EVENT_TIMESTAMP_COL


def push_shifted_online_features(num_customers: int = 200, seed: int = 99) -> list[str]:
    """Write drifted feature vectors to Feast Redis online store to simulate real-time shift."""
    settings = get_settings()
    store = get_feature_store(settings)
    rng = np.random.default_rng(seed)

    now = datetime.now(UTC)
    customer_ids = [f"cust_{i:05d}" for i in range(num_customers)]
    rows = []
    for cid in customer_ids:
        avg_tx = float(np.clip(rng.lognormal(mean=5.95, sigma=0.45), 60.0, 6000.0))
        tx_count = rng.poisson(lam=16)
        util = float(np.clip(rng.beta(a=5.5, b=2.0), 0.10, 0.99))
        dti = float(np.clip(rng.normal(0.52, 0.08), 0.10, 0.98))
        rows.append(
            {
                ENTITY_KEY: cid,
                EVENT_TIMESTAMP_COL: pd.Timestamp(now),
                "created_timestamp": pd.Timestamp(now),
                "tx_count_7d": tx_count,
                "tx_amount_sum_30d": round(avg_tx * max(tx_count, 1) * 3.5, 2),
                "avg_tx_amount_30d": round(avg_tx, 2),
                "credit_utilization_ratio": round(util, 4),
                "days_since_last_delinquency": int(rng.integers(5, 180)),
                "debt_to_income_ratio": round(dti, 4),
                "account_tier": str(
                    rng.choice(["basic", "standard", "gold"], p=[0.45, 0.40, 0.15])
                ),
            }
        )

    df = pd.DataFrame(rows)
    store.write_to_online_store(feature_view_name="customer_risk_stats", df=df)
    return customer_ids


def send_traffic(
    *,
    api_url: str,
    mode: str,
    count: int,
    customers: int,
    delay_ms: int = 5,
    seed: int = 123,
) -> None:
    """Dispatch HTTP /predict requests for normal or drifted traffic regimes."""
    rng = np.random.default_rng(seed)
    customer_ids = (
        push_shifted_online_features(num_customers=customers, seed=seed)
        if mode == "drift"
        else [f"cust_{i:05d}" for i in range(customers)]
    )

    latencies: list[float] = []
    versions: set[str] = set()
    with httpx.Client(timeout=10.0) as client:
        for idx in range(count):
            cid = customer_ids[idx % len(customer_ids)]
            loan_amt = (
                float(np.clip(rng.lognormal(mean=9.0, sigma=0.6), 1000.0, 90_000.0))
                if mode == "drift"
                else float(np.clip(rng.lognormal(mean=8.2, sigma=0.55), 500.0, 45_000.0))
            )
            resp = client.post(
                f"{api_url.rstrip('/')}/predict",
                json={"customer_id": cid, "requested_loan_amount": round(loan_amt, 2)},
            )
            resp.raise_for_status()
            body = resp.json()
            latencies.append(float(body["latency_ms"]))
            versions.add(str(body["model_version"]))
            if delay_ms > 0:
                time.sleep(delay_ms / 1000.0)

    p95 = float(np.percentile(latencies, 95)) if latencies else 0.0
    print(
        f"Sent {count} requests (mode={mode}): p95_latency={p95:.2f}ms, "
        f"model_versions={sorted(versions)}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate live inference requests.")
    parser.add_argument("--api-url", default="http://localhost:8000")
    parser.add_argument("--mode", choices=["normal", "drift"], default="normal")
    parser.add_argument("--count", type=int, default=350)
    parser.add_argument("--customers", type=int, default=200)
    parser.add_argument("--delay-ms", type=int, default=5)
    args = parser.parse_args()

    send_traffic(
        api_url=args.api_url,
        mode=args.mode,
        count=args.count,
        customers=args.customers,
        delay_ms=args.delay_ms,
    )


if __name__ == "__main__":
    main()

