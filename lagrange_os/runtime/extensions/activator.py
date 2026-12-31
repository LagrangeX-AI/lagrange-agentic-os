"""Extension activation, checks, and snapshot creation."""

from __future__ import annotations

from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Mapping

from lagrange_os.common.hashing import stable_json_hash
from lagrange_os.common.serialization import assert_json_safe as assert_common_json_safe
from lagrange_os.common.serialization import freeze_json_mapping
from lagrange_os.common.time import now_iso
from lagrange_os.extensions.contracts import (
    ExtensionActivationConfig,
    ExtensionComposition,
    ExtensionSnapshot,
    ExtensionSnapshotEntry,
    ExtensionType,
    RuntimeExtensionSnapshot,
)
from lagrange_os.extensions.hooks import HookCapabilities
from lagrange_os.runtime.contracts.errors import RuntimeContractError
from lagrange_os.runtime.extensions.policies import (
    EXTENSION_CONSTRUCTION_ORDER,
    default_extension_composition_policy,
    extension_lifecycle,
)
from lagrange_os.runtime.extensions.registry import (
    InMemoryExtensionRegistry,
    RegisteredExtension,
)
from lagrange_os.runtime.profiles.profile import RuntimeProfile


@dataclass(frozen=True)
class ResolvedExtension:
    """Selected provider and the immutable configuration passed to its factory."""

    registered: RegisteredExtension
    config: Mapping[str, object]

    def __post_init__(self) -> None:
        object.__setattr__(self, "config", freeze_json_mapping(self.config))


@dataclass(frozen=True)
class ExtensionActivationPlan:
    """Runtime activation plan consumed by the composition root."""

    run_id: str
    profile: RuntimeProfile
    resolved_extensions: tuple[ResolvedExtension, ...]
    snapshot: ExtensionSnapshot


class ExtensionActivator:
    """Resolve catalog entries into one run's active extension set."""

    def __init__(
        self,
        registry: InMemoryExtensionRegistry,
    ) -> None:
        self.registry = registry
        self._compositions = MappingProxyType(default_extension_composition_policy())

    def activate(
        self,
        *,
        run_id: str,
        profile: RuntimeProfile,
        runtime_snapshot_id: str,
        resolved: tuple[ResolvedExtension, ...] | None = None,
    ) -> ExtensionActivationPlan:
        """Prepare an unconstructed Run plan linked to the resolved Runtime composition."""
        resolved = self.resolve(profile) if resolved is None else resolved
        snapshot = self.snapshot(
            run_id=run_id,
            profile=profile,
            resolved=resolved,
            runtime_snapshot_id=runtime_snapshot_id,
            created_ids=frozenset(),
        )
        return ExtensionActivationPlan(
            run_id=run_id,
            profile=profile,
            resolved_extensions=resolved,
            snapshot=snapshot,
        )

    def resolve(self, profile: RuntimeProfile) -> tuple[ResolvedExtension, ...]:
        """Resolve a Profile without creating a Run-owned activation snapshot."""

        return self._resolve(
            profile=profile,
            activation_configs=self._profile_activation_configs(profile),
        )

    def _resolve(
        self,
        *,
        profile: RuntimeProfile,
        activation_configs: tuple[ExtensionActivationConfig, ...],
    ) -> tuple[ResolvedExtension, ...]:
        grouped: dict[ExtensionType, list[ExtensionActivationConfig]] = {}
        for activation_config in activation_configs:
            grouped.setdefault(activation_config.type, []).append(activation_config)

        resolved: list[ResolvedExtension] = []
        for extension_type in EXTENSION_CONSTRUCTION_ORDER:
            if extension_type not in grouped:
                continue
            composition = self._composition(extension_type)
            resolved_for_type = [
                self._resolved_extension(
                    activation_config=activation_config,
                    profile=profile,
                )
                for activation_config in grouped[extension_type]
            ]
            resolved.extend(
                self._compose(
                    extension_type=extension_type,
                    composition=composition,
                    resolved=resolved_for_type,
                )
            )

        return tuple(resolved)

    def _resolved_extension(
        self,
        *,
        activation_config: ExtensionActivationConfig,
        profile: RuntimeProfile,
    ) -> ResolvedExtension:
        registered = self.registry.get(activation_config.type, activation_config.id)
        manifest = registered.manifest
        if manifest.supported_profiles and profile.name not in manifest.supported_profiles:
            raise RuntimeContractError(
                "runtime.scope.denied",
                f"{manifest.type}:{manifest.id} does not support profile {profile.name}",
            )

        config = registered.manifest.default_config
        _assert_json_safe(config, "extension config")
        return ResolvedExtension(
            registered=registered,
            config=config,
        )

    def _compose(
        self,
        *,
        extension_type: ExtensionType,
        composition: ExtensionComposition,
        resolved: list[ResolvedExtension],
    ) -> tuple[ResolvedExtension, ...]:
        if composition == "singleton":
            if not resolved:
                return ()
            if len(resolved) > 1:
                raise RuntimeContractError(
                    "runtime.extension.conflict",
                    f"Multiple active extensions for singleton extension type {extension_type}",
                )
            return (resolved[0],)
        return tuple(_unique_by_type_id(resolved))

    def snapshot(
        self,
        *,
        run_id: str,
        profile: RuntimeProfile,
        runtime_snapshot_id: str,
        resolved: tuple[ResolvedExtension, ...],
        created_ids: frozenset[str],
        failed_id: str | None = None,
    ) -> ExtensionSnapshot:
        """Record actual Run construction outcomes and its fixed Runtime composition."""
        run_extensions = tuple(
            item for item in resolved if extension_lifecycle(item.registered.manifest.type) == "run"
        )
        return ExtensionSnapshot(
            snapshot_id=f"{run_id}:extensions",
            run_id=run_id,
            profile=profile.name,
            execution_mode=profile.execution_mode,
            entries=self._snapshot_entries(run_extensions, created_ids, failed_id),
            created_at=now_iso(),
            runtime_snapshot_id=runtime_snapshot_id,
        )

    def runtime_snapshot(
        self,
        *,
        runtime_instance_id: str,
        profile: RuntimeProfile,
        resolved: tuple[ResolvedExtension, ...],
        created_ids: frozenset[str],
        failed_id: str | None = None,
    ) -> RuntimeExtensionSnapshot:
        """Record Runtime construction successes, failure and unattempted providers."""
        runtime_extensions = tuple(
            item
            for item in resolved
            if extension_lifecycle(item.registered.manifest.type) == "runtime"
        )
        return RuntimeExtensionSnapshot(
            snapshot_id=f"{runtime_instance_id}:extensions",
            runtime_instance_id=runtime_instance_id,
            profile=profile.name,
            entries=tuple(
                replace(
                    entry,
                    hook_capabilities=profile.hook_capabilities.get(entry.id, HookCapabilities()),
                )
                if entry.type == "hook"
                else entry
                for entry in self._snapshot_entries(runtime_extensions, created_ids, failed_id)
            ),
            allow_hook_budget_freeze=bool(profile.allow_hook_budget_freeze),
            max_hook_freeze_s=profile.max_hook_freeze_s,
            created_at=now_iso(),
        )

    def _snapshot_entries(
        self,
        resolved: tuple[ResolvedExtension, ...],
        created_ids: frozenset[str],
        failed_id: str | None,
    ) -> tuple[ExtensionSnapshotEntry, ...]:
        selected = {item.registered.manifest.id for item in resolved}
        if not created_ids <= selected or (failed_id is not None and failed_id not in selected):
            raise RuntimeContractError(
                "runtime.extension.invalid_snapshot",
                "Construction facts must reference selected providers.",
            )
        if failed_id in created_ids:
            raise RuntimeContractError(
                "runtime.extension.invalid_snapshot",
                "A provider cannot be both created and failed.",
            )
        return tuple(
            ExtensionSnapshotEntry(
                id=item.registered.manifest.id,
                type=item.registered.manifest.type,
                version=item.registered.manifest.version,
                composition=self._composition(item.registered.manifest.type),
                config_hash=stable_json_hash(item.config),
                provider_ref=item.registered.manifest.factory_ref,
                status=(
                    "created"
                    if item.registered.manifest.id in created_ids
                    else "failed"
                    if item.registered.manifest.id == failed_id
                    else "not_created"
                ),
                required_runtime_capabilities=item.registered.manifest.required_runtime_capabilities,
            )
            for item in resolved
        )

    def _composition(self, extension_type: ExtensionType) -> ExtensionComposition:
        try:
            return self._compositions[extension_type]
        except KeyError as exc:
            raise RuntimeContractError(
                "runtime.extension.unsupported_type",
                f"Unsupported extension type: {extension_type}",
            ) from exc

    @staticmethod
    def _profile_activation_configs(
        profile: RuntimeProfile,
    ) -> tuple[ExtensionActivationConfig, ...]:
        activation_configs: list[ExtensionActivationConfig] = []
        for extension_type, ids in profile.active_extension_ids.items():
            activation_configs.extend(
                ExtensionActivationConfig(
                    type=extension_type,
                    id=extension_id,
                )
                for extension_id in ids
            )
        return tuple(activation_configs)


def _unique_by_type_id(
    resolved: list[ResolvedExtension],
) -> tuple[ResolvedExtension, ...]:
    seen: set[tuple[ExtensionType, str]] = set()
    unique: list[ResolvedExtension] = []
    for item in resolved:
        key = (item.registered.manifest.type, item.registered.manifest.id)
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)
    return tuple(unique)


def _assert_json_safe(value: object, label: str) -> None:
    try:
        assert_common_json_safe(value)
    except TypeError as exc:
        raise RuntimeContractError(
            "runtime.contract.invalid_payload",
            f"{label} must be JSON-safe.",
        ) from exc
