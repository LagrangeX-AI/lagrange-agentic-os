"""Credential-free original storage identity, independent of facts and execution."""

from dataclasses import dataclass

STORAGE_SCHEMA_VERSION = 5


@dataclass(frozen=True)
class StorageNamespace:
    """Original logical namespace; schema placement belongs to the provider."""

    runtime_instance_id: str
    scene_id: str
    scene_epoch: int
    schema_version: int = STORAGE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        for value in (self.runtime_instance_id, self.scene_id):
            if type(value) is not str or not value.strip():
                raise ValueError("Storage identity must be nonempty text.")
        for version in (self.scene_epoch, self.schema_version):
            if type(version) is not int or version < 1:
                raise ValueError("Storage identity versions must be positive integers.")


@dataclass(frozen=True)
class StorageLocator:
    """Match one trusted App provider configuration without persisting credentials."""

    provider_id: str
    provider_version: str
    config_digest: str
    namespace: StorageNamespace

    def __post_init__(self) -> None:
        for value in (self.provider_id, self.provider_version, self.config_digest):
            if type(value) is not str or not value.strip():
                raise ValueError("Storage locator fields must be nonempty text.")
        if not isinstance(self.namespace, StorageNamespace):
            raise TypeError("Storage locator requires its original namespace.")
