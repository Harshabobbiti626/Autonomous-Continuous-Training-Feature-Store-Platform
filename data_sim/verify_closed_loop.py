"""End-to-end closed-loop verification harness for the live Docker/K8s stack."""

from __future__ import annotations

import argparse
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx

from data_sim.generate_historical import generate_credit_risk_dataset, save_and_publish_dataset
from data_sim.simulate_traffic import send_traffic
from mlops_common.config import get_settings


def verify_closed_loop(api_url: str, timeout_seconds: int = 180) -> None:
    """Verify v1 -> covariate shift -> drift alert -> retrain -> v2 @champion hot-reload."""
    settings = get_settings()

    with httpx.Client(timeout=5.0) as client:
        health = client.get(f"{api_url.rstrip('/')}/health")
        health.raise_for_status()
        initial_version = health.json().get("model_version")
        if not initial_version:
            raise RuntimeError("No champion model loaded before verification. Run bootstrap first.")

    print(f"[1/4] Initial active @champion version: v{initial_version}")

    # Seed fresh shifted labeled records into offline store so label-freshness check passes
    shifted_df = generate_credit_risk_dataset(
        num_customers=300,
        snapshots_per_customer=2,
        start_time=datetime.now(UTC) - timedelta(hours=6),
        mode="shifted",
        seed=777,
    )
    save_and_publish_dataset(
        shifted_df,
        output_path=Path("data/processed/customer_risk_features.parquet"),
        settings=settings,
        upload_minio=True,
        write_postgres=True,
        append=True,
    )
    print(f"[2/4] Published {len(shifted_df)} fresh shifted labeled rows to offline store.")

    # Emit 2 consecutive drifted windows to clear persistence gate
    window_events = settings.drift_window_size * settings.retrain_consecutive_windows + 40
    print(
        f"[3/4] Streaming {window_events} drifted requests through "
        "FastAPI -> Kafka -> Evidently..."
    )
    send_traffic(api_url=api_url, mode="drift", count=window_events, customers=200, delay_ms=2)

    print(
        f"[4/4] Waiting up to {timeout_seconds}s for autonomous retraining "
        "& @champion promotion..."
    )
    deadline = time.monotonic() + timeout_seconds
    with httpx.Client(timeout=5.0) as client:
        while time.monotonic() < deadline:
            resp = client.get(f"{api_url.rstrip('/')}/health")
            current_version = resp.json().get("model_version")
            if current_version and str(current_version) != str(initial_version):
                print(
                    f"SUCCESS: Autonomous loop promoted & hot-reloaded "
                    f"v{initial_version} -> v{current_version}"
                )
                return
            time.sleep(5)

    raise TimeoutError(
        f"Champion version remained v{initial_version} after {timeout_seconds}s. "
        "Check drift-worker and retrain-controller logs."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify closed-loop MLOps retraining.")
    parser.add_argument("--api-url", default="http://localhost:8000")
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()
    verify_closed_loop(api_url=args.api_url, timeout_seconds=args.timeout)


if __name__ == "__main__":
    main()

