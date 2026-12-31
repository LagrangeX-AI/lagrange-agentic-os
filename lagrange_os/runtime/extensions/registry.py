"""In-memory extension registry."""

from __future__ import annotations

from dataclasses import dataclass

from lagrange_os.extensions.contracts import (
    ExtensionBundle,
    ExtensionManifest,
    ExtensionType,
)
from lagrange_os.harness.extensions.interfaces import ExtensionProvider
from lagrange_os.runtime.contracts.errors import RuntimeContractError


@dataclass(frozen=True)
class RegisteredExtension:
    """Registered provider fact stored by the Runtime extension registry."""

    manifest: ExtensionManifest
    provider: ExtensionProvider
    bundle_name: str
    bundle_version: str


class InMemoryExtensionRegistry:
    """Registry that records providers without creating runtime objects."""

    def __init__(self) -> None:
        self._entries: dict[str, RegisteredExtension] = {}

    def register_bundle(self, bundle: ExtensionBundle) -> None:
        """Validate the complete bundle before adding any provider to the catalog."""
        pending: dict[str, RegisteredExtension] = {}
        for provider in bundle.providers:
            manifest = self._manifest(provider)
            if not isinstance(provider, ExtensionProvider):
                raise RuntimeContractError(
                    "runtime.extension.invalid_provider",
                    "Extension provider requires create(deps).",
                )
            self._validate_manifest(manifest)
            key = manifest.id
            if key in self._entries or key in pending:
                raise RuntimeContractError(
                    "runtime.extension.duplicate",
                    f"Duplicate extension: {manifest.type}:{manifest.id}",
                )
            pending[key] = RegisteredExtension(
                manifest=manifest,
                provider=provider,
                bundle_name=bundle.name,
                bundle_version=bundle.version,
            )
        self._entries.update(pending)

    def get(
        self,
        extension_type: ExtensionType,
        extension_id: str,
    ) -> RegisteredExtension:
        """Return a registered provider of the requested type or reject lookup."""
        try:
            entry = self._entries[extension_id]
            if entry.manifest.type != extension_type:
                raise KeyError(extension_id)
            return entry
        except KeyError as exc:
            raise RuntimeContractError(
                "runtime.extension.not_found",
                f"Extension not found: {extension_type}:{extension_id}",
            ) from exc

    def has(self, extension_type: ExtensionType, extension_id: str) -> bool:
        """Check the catalog identity and type without creating an extension."""
        entry = self._entries.get(extension_id)
        return entry is not None and entry.manifest.type == extension_type

    def entries(self) -> tuple[RegisteredExtension, ...]:
        return tuple(self._entries.values())

    @staticmethod
    def _manifest(provider: object) -> ExtensionManifest:
        manifest = getattr(provider, "manifest", None)
        if not isinstance(manifest, ExtensionManifest):
            raise RuntimeContractError(
                "runtime.extension.invalid_manifest",
                "Extension provider requires an ExtensionManifest.",
            )
        return manifest

    @staticmethod
    def _validate_manifest(manifest: ExtensionManifest) -> None:
        if not manifest.id.strip() or not manifest.version.strip():
            raise RuntimeContractError(
                "runtime.extension.invalid_manifest",
                "Extension id and version must be non-empty.",
            )
