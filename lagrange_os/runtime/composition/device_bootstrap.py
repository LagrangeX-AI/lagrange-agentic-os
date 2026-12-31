"""Build the Runtime-scoped device catalogue from validated device profiles.

Devices reach the Runtime only through the registered ``device_integration``
providers assembled by the deployment composition from its locked Scene
snapshot. Runtime never registers, claims or releases devices in an external
directory, and never queries a global device pool: the profiles produced here
are the complete, fixed execution catalogue for this Runtime's whole lifetime.

Every structural check runs before any physical connection so an inconsistent
assembly is rejected without a physical side effect.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

from lagrange_os.device_api.execution import DeviceProfile
from lagrange_os.runtime.contracts.errors import RuntimeContractError
from lagrange_os.runtime.extensions.activator import ResolvedExtension
from lagrange_os.runtime.extensions.device_integration import (
    AnomalyReporter,
    bind_anomaly_callback,
)
from lagrange_os.runtime.extensions.interfaces import RuntimeExtensionDeps, RuntimeExtensionProvider
from lagrange_os.runtime.external_calls import external_call
from lagrange_os.world_state import WorldDevice


def bootstrap_device_integrations(
    *,
    resolved: tuple[ResolvedExtension, ...],
    anomaly_callback: AnomalyReporter,
    deps_factory: Callable[[ResolvedExtension], RuntimeExtensionDeps],
    on_creating: Callable[[str], None],
    on_created: Callable[[str], None],
) -> dict[str, DeviceProfile]:
    """Construct selected device providers from an already validated activation set.

    Runtime resolves the complete profile before this call. Unselected catalog
    candidates are never constructed. Callbacks record actual construction for
    Runtime snapshots; OS validation failures and external factory failures stay
    distinct, and cancellation retains its original process-level semantics.
    """
    profiles_by_extension_id: dict[str, DeviceProfile] = {}
    for item in resolved:
        if item.registered.manifest.type != "device_integration":
            continue
        extension_id = item.registered.manifest.id
        on_creating(extension_id)
        deps = deps_factory(item)
        provider = cast(RuntimeExtensionProvider, item.registered.provider)
        with external_call("runtime.device.provider_create_failed"):
            bind_anomaly_callback(provider, anomaly_callback)
            created = provider.create(deps)
        if not isinstance(created, DeviceProfile):
            raise RuntimeContractError(
                "runtime.extension.invalid_instance",
                "device_integration provider must return DeviceProfile.",
            )
        profiles_by_extension_id[extension_id] = created
        on_created(extension_id)
    validate_device_catalogue(profiles_by_extension_id)
    return profiles_by_extension_id


def validate_device_catalogue(
    profiles_by_extension_id: dict[str, DeviceProfile],
) -> tuple[WorldDevice, ...]:
    """Return the merged static catalogue, rejecting duplicate device identities.

    Duplicate detection lives here rather than in the resource pool so that a
    conflicting assembly is refused before any physical object is constructed.
    """

    catalogue: dict[str, WorldDevice] = {}
    for profile in profiles_by_extension_id.values():
        for device in profile.world_devices():
            if device.device_id in catalogue:
                raise RuntimeContractError(
                    "runtime.device.identity_conflict",
                    f"Device id is registered by multiple integrations: {device.device_id}",
                )
            catalogue[device.device_id] = device
    return tuple(catalogue.values())
