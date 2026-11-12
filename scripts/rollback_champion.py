"""Instant 1-command MLflow @champion alias rollback utility."""

from __future__ import annotations

import argparse

import httpx
import mlflow
from mlflow.tracking import MlflowClient

from mlops_common.config import get_settings


def rollback_champion(target_version: str | None = None, reload_url: str | None = None) -> str:
    """Revert @champion alias to target_version or the recorded previous_champion_version tag."""
    settings = get_settings()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)

    reg_model = client.get_registered_model(settings.mlflow_model_name)
    resolved_version = target_version or reg_model.tags.get("previous_champion_version")
    if not resolved_version:
        raise RuntimeError(
            "No target version supplied and no 'previous_champion_version' tag found."
        )

    client.set_registered_model_alias(
        name=settings.mlflow_model_name,
        alias=settings.mlflow_champion_alias,
        version=str(resolved_version),
    )
    print(
        f"Reverted {settings.mlflow_model_name}@{settings.mlflow_champion_alias} "
        f"-> v{resolved_version}"
    )

    if reload_url:
        with httpx.Client(timeout=5.0) as http:
            resp = http.post(reload_url)
            resp.raise_for_status()
            print(f"Hot-reloaded inference server: {resp.json()}")

    return str(resolved_version)


def main() -> None:
    parser = argparse.ArgumentParser(description="Rollback @champion MLflow alias safely.")
    parser.add_argument("--version", default=None, help="Explicit model version to restore.")
    parser.add_argument("--reload-url", default="http://localhost:8000/admin/reload")
    args = parser.parse_args()
    rollback_champion(target_version=args.version, reload_url=args.reload_url)


if __name__ == "__main__":
    main()

