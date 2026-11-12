"""Programmatic Feast FeatureStore factory supporting Docker/K8s and isolated tests."""

from __future__ import annotations

from pathlib import Path

from feast import FeatureStore
from feast.infra.offline_stores.dask import DaskOfflineStoreConfig
from feast.infra.online_stores.redis import RedisOnlineStoreConfig
from feast.infra.online_stores.sqlite import SqliteOnlineStoreConfig
from feast.infra.registry.sql import SqlRegistryConfig
from feast.repo_config import RegistryConfig, RepoConfig

from mlops_common.config import PlatformSettings


def build_repo_config(
    settings: PlatformSettings,
    local_test_dir: Path | None = None,
) -> RepoConfig:
    """Construct a Feast RepoConfig for either production (Postgres+Redis) or isolated tests."""
    if local_test_dir is not None:
        local_test_dir.mkdir(parents=True, exist_ok=True)
        return RepoConfig(
            project=settings.feast_project,
            provider="local",
            registry=RegistryConfig(path=str(local_test_dir / "registry.db")),
            offline_store=DaskOfflineStoreConfig(),
            online_store=SqliteOnlineStoreConfig(path=str(local_test_dir / "online_store.db")),
            entity_key_serialization_version=3,
        )

    return RepoConfig(
        project=settings.feast_project,
        provider="local",
        registry=SqlRegistryConfig(
            registry_type="sql",
            path=settings.feast_registry_uri,
        ),
        offline_store=DaskOfflineStoreConfig(),
        online_store=RedisOnlineStoreConfig(
            connection_string=settings.redis_connection_string,
        ),
        entity_key_serialization_version=3,
    )


def get_feature_store(
    settings: PlatformSettings,
    local_test_dir: Path | None = None,
) -> FeatureStore:
    """Instantiate a Feast FeatureStore bound to the configured environment."""
    config = build_repo_config(settings=settings, local_test_dir=local_test_dir)
    return FeatureStore(config=config)
