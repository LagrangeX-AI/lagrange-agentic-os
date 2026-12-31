"""Construct selected Runtime services before any physical device can start."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

from lagrange_os.common.deadline import Deadline
from lagrange_os.extensions.hooks import HookControl
from lagrange_os.extensions.interfaces import ExtensionResourceOwner
from lagrange_os.runtime.contracts.errors import RuntimeContractError
from lagrange_os.runtime.contracts.execution import ExecutionRecordsService
from lagrange_os.runtime.contracts.scene import RuntimeServiceContext
from lagrange_os.runtime.extensions.activator import ResolvedExtension
from lagrange_os.runtime.extensions.interfaces import RuntimeExtensionDeps, RuntimeExtensionProvider
from lagrange_os.runtime.extensions.resources import _ExtensionResources
from lagrange_os.runtime.external_calls import external_call
from lagrange_os.world_state import WorldStateService


@dataclass(frozen=True)
class RuntimeServices:
    """Actual selected instances with distinct world and execution report authority."""

    world_state: WorldStateService
    execution_records: ExecutionRecordsService


def validate_runtime_services(resolved: tuple[ResolvedExtension, ...]) -> None:
    """Reject missing mandatory capabilities before any provider allocates resources."""
    selected = {item.registered.manifest.type for item in resolved}
    missing = {"storage", "world_state", "execution_records"} - selected
    if missing:
        raise RuntimeContractError(
            "runtime.extension.required_missing", f"Missing Runtime providers: {sorted(missing)}"
        )


def bootstrap_runtime_services(
    *,
    resolved: tuple[ResolvedExtension, ...],
    context: RuntimeServiceContext,
    resources: _ExtensionResources,
    owner: ExtensionResourceOwner,
    storage_resource_id: str,
    on_creating: Callable[[str], None],
    on_created: Callable[[str], None],
    timeout_s: float,
) -> RuntimeServices:
    """Create only selected Runtime service views, checking their explicit narrow contracts."""
    instances: dict[str, object] = {}
    for item in resolved:
        extension_type = item.registered.manifest.type
        if extension_type not in {"execution_records", "world_state"}:
            continue
        protocol = {
            "execution_records": ExecutionRecordsService,
            "world_state": WorldStateService,
        }[extension_type]
        created = create_runtime_extension(
            item,
            context=context,
            resources=resources,
            owner=owner,
            dependency_resource_ids=(storage_resource_id,),
            on_creating=on_creating,
            on_created=on_created,
            protocol=protocol,
            timeout_s=timeout_s,
        )
        instances[extension_type] = created
    return RuntimeServices(
        world_state=cast(WorldStateService, instances["world_state"]),
        execution_records=cast(ExecutionRecordsService, instances["execution_records"]),
    )


def create_runtime_extension(
    item: ResolvedExtension,
    *,
    context: RuntimeServiceContext,
    resources: _ExtensionResources,
    owner: ExtensionResourceOwner,
    dependency_resource_ids: tuple[str, ...],
    on_creating: Callable[[str], None],
    on_created: Callable[[str], None],
    hook_control: HookControl | None = None,
    protocol: type | None = None,
    timeout_s: float,
) -> object:
    """Reserve, enter, construct and publish one original factory with real resource users."""
    extension_id = item.registered.manifest.id
    deadline = Deadline(timeout_s)
    ticket = resources.begin(
        owner,
        f"{context.runtime_instance_id}:factory:{extension_id}",
        resource_ids=dependency_resource_ids,
    )
    succeeded = False
    try:
        resources.enter(ticket)
        on_creating(extension_id)
        deps = RuntimeExtensionDeps(
            item.config,
            context,
            resources.registrar(owner, extension_id, construction=ticket),
            timeout_s=deadline.remaining(),
            hook_control=hook_control,
        )
        with external_call("runtime.extension.provider_create_failed"):
            created = cast(RuntimeExtensionProvider, item.registered.provider).create(deps)
            complete = protocol is None or all(
                callable(getattr(created, name, None))
                for name in dir(protocol)
                if not name.startswith("_") and callable(getattr(protocol, name))
            )
        if not complete:
            raise RuntimeContractError(
                "runtime.extension.invalid_instance",
                f"{item.registered.manifest.type} provider does not implement "
                "its required capabilities.",
            )
        on_created(extension_id)
        resources.publish(ticket)
        succeeded = True
        return created
    finally:
        result = resources.finish(ticket)
        if succeeded and not result.publish:
            raise RuntimeContractError(
                "runtime.extension.resource_registration_closed",
                "Factory completed after its original publication permission was revoked.",
            )
