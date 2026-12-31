"""Select actual Run extensions and narrow child capabilities without new factories."""

from collections.abc import Mapping
from dataclasses import replace
from typing import cast

from lagrange_os.device_api.execution import DeviceProfile
from lagrange_os.extensions.contracts import ExtensionSnapshot, ExtensionType
from lagrange_os.harness.devices.contracts import DeviceCapabilityGrant
from lagrange_os.harness.governance.guardrails import GuardrailPolicy
from lagrange_os.harness.governance.human_tasks import HumanTaskProvider
from lagrange_os.harness.loop.interfaces import AgentLoop
from lagrange_os.harness.orchestration.sub_agents import SubAgentSpec
from lagrange_os.harness.tools.contracts import ToolSpec
from lagrange_os.runtime.contracts.errors import RuntimeContractError
from lagrange_os.runtime.extensions import ExtensionActivationPlan

from ._composition_contracts import _CreatedExtensions, _EffectiveExtensions, _RunCompositionScope


def _selected_extension_ids(plan: ExtensionActivationPlan, scope: _RunCompositionScope) -> set[str]:
    selected = {item.registered.manifest.id for item in plan.resolved_extensions}
    if scope.agent_loop is not None:
        selected.difference_update(
            item.registered.manifest.id
            for item in plan.resolved_extensions
            if item.registered.manifest.type == "agent_loop"
        )
    for kind, allowed, sources in (
        ("tool", scope.allowed_tool_names, scope.parent_tool_source_extension_ids),
        ("sub_agent", scope.allowed_sub_agent_names, scope.parent_sub_agent_source_extension_ids),
    ):
        if allowed is None:
            continue
        if sources is None or any(name not in sources for name in allowed):
            raise RuntimeContractError(
                "runtime.delegate.target_unavailable",
                "Child capability has no validated parent source.",
            )
        active_ids = {
            item.registered.manifest.id
            for item in plan.resolved_extensions
            if item.registered.manifest.type == kind
        }
        requested_ids = {sources[name] for name in allowed}
        if not requested_ids <= active_ids:
            raise RuntimeContractError(
                "runtime.delegate.target_unavailable", "Child capability source is not active."
            )
        selected.difference_update(active_ids - requested_ids)
    return selected


def _validate_child_source(
    extension_id: str, extension_type: ExtensionType, created: object, scope: _RunCompositionScope
) -> None:
    sources = (
        scope.parent_tool_source_extension_ids
        if extension_type == "tool"
        else scope.parent_sub_agent_source_extension_ids
        if extension_type == "sub_agent"
        else None
    )
    if not scope.is_child or sources is None:
        return
    allowed = (
        scope.allowed_tool_names if extension_type == "tool" else scope.allowed_sub_agent_names
    )
    from lagrange_os.runtime.external_calls import external_call

    with external_call("runtime.extension.provider_create_failed"):
        name = getattr(getattr(created, "spec", None), "name", None)
    if (
        not isinstance(name, str)
        or sources.get(name) != extension_id
        or (allowed is not None and name not in allowed)
    ):
        raise RuntimeContractError(
            "runtime.extension.invalid_instance", "Child capability differs from its parent source."
        )


def _select_agent_loop(
    created: _CreatedExtensions,
    explicit: AgentLoop | None,
) -> AgentLoop:
    selected = explicit or cast(
        AgentLoop | None,
        _one_or_none(created.instances.get("agent_loop", ())),
    )
    if selected is None:
        raise RuntimeContractError(
            "runtime.extension.required_missing",
            "agent_loop is required.",
        )
    return selected


def _effective_extensions(
    plan: ExtensionActivationPlan,
    created: _CreatedExtensions,
    grants: tuple[DeviceCapabilityGrant, ...],
    scope: _RunCompositionScope,
    agent_loop: AgentLoop,
) -> _EffectiveExtensions:
    sub_agents = _filter_named_extensions(
        created.instances.get("sub_agent", ()),
        scope.allowed_sub_agent_names,
    )
    tools = _filter_named_extensions(
        created.instances.get("tool", ()),
        scope.allowed_tool_names,
    )
    sub_agent_source_ids = _sub_agent_source_extension_ids(sub_agents, created.by_id)
    tool_source_ids = _tool_source_extension_ids(tools, created.by_id)
    return _EffectiveExtensions(
        agent_loop=agent_loop,
        guardrail_policies=cast(
            tuple[GuardrailPolicy, ...], created.instances.get("guardrail_policy", ())
        ),
        human_task_provider=cast(
            HumanTaskProvider | None, _one_or_none(created.instances.get("human_task", ()))
        ),
        sub_agents=sub_agents,
        tools=tools,
        sub_agent_source_ids=sub_agent_source_ids,
        tool_source_ids=tool_source_ids,
        snapshot=_effective_snapshot(
            plan.snapshot,
            created_by_extension_id=created.by_id,
            explicit_agent_loop=scope.agent_loop is not None,
            child_loop_source_extension_id=scope.child_loop_source_extension_id,
            allowed_tool_names=scope.allowed_tool_names,
            allowed_sub_agent_names=scope.allowed_sub_agent_names,
            device_ids=(tuple(grant.device_id for grant in grants) if scope.is_child else None),
        ),
    )


def _one_or_none(values: tuple[object, ...] | list[object]) -> object | None:
    if not values:
        return None
    if len(values) > 1:
        raise RuntimeContractError(
            "runtime.extension.conflict",
            "Expected at most one active singleton instance.",
        )
    return values[0]


def _filter_named_extensions(
    values: tuple[object, ...] | list[object],
    allowed_names: tuple[str, ...] | None,
) -> tuple[object, ...]:
    if allowed_names is None:
        return tuple(values)
    allowed = set(allowed_names)
    return tuple(
        value for value in values if getattr(getattr(value, "spec", None), "name", None) in allowed
    )


def _effective_snapshot(
    snapshot: ExtensionSnapshot,
    *,
    created_by_extension_id: Mapping[str, object],
    explicit_agent_loop: bool,
    child_loop_source_extension_id: str | None,
    allowed_tool_names: tuple[str, ...] | None,
    allowed_sub_agent_names: tuple[str, ...] | None,
    device_ids: tuple[str, ...] | None,
) -> ExtensionSnapshot:
    """Return the extension set actually visible to this root or child run."""

    allowed_by_type = {
        "tool": None if allowed_tool_names is None else set(allowed_tool_names),
        "sub_agent": (None if allowed_sub_agent_names is None else set(allowed_sub_agent_names)),
    }
    allowed_devices = None if device_ids is None else set(device_ids)
    entries = []
    for entry in snapshot.entries:
        if entry.type == "agent_loop" and explicit_agent_loop:
            continue
        allowed_names = allowed_by_type.get(entry.type)
        if allowed_names is not None:
            created = created_by_extension_id.get(entry.id)
            if (
                entry.id != child_loop_source_extension_id
                and getattr(getattr(created, "spec", None), "name", None) not in allowed_names
            ):
                continue
        if entry.type == "device_integration" and allowed_devices is not None:
            created = created_by_extension_id[entry.id]
            profiles = (created,) if isinstance(created, DeviceProfile) else ()
            if not any(
                instance.device_id in allowed_devices
                for profile in profiles
                for instance in profile.topology.instances
            ):
                continue
        entries.append(replace(entry, status="created"))
    return replace(snapshot, entries=tuple(entries))


def _sub_agent_source_extension_ids(
    effective_sub_agents: tuple[object, ...],
    created_by_extension_id: Mapping[str, object],
) -> dict[str, str]:
    effective_names: set[str] = set()
    for instance in effective_sub_agents:
        spec = getattr(instance, "spec", None)
        if isinstance(spec, SubAgentSpec):
            effective_names.add(spec.name)
    extension_ids: dict[str, str] = {}
    for extension_id, created in created_by_extension_id.items():
        spec = getattr(created, "spec", None)
        if not isinstance(spec, SubAgentSpec) or spec.name not in effective_names:
            continue
        if spec.name in extension_ids:
            raise RuntimeContractError(
                "runtime.extension.conflict",
                f"Duplicate SubAgent name: {spec.name}",
            )
        extension_ids[spec.name] = extension_id
    return extension_ids


def _tool_source_extension_ids(
    effective_tools: tuple[object, ...],
    created_by_extension_id: Mapping[str, object],
) -> dict[str, str]:
    """Map effective Tool names back to their source extension ids."""

    effective_names: set[str] = set()
    for instance in effective_tools:
        spec = getattr(instance, "spec", None)
        if isinstance(spec, ToolSpec):
            effective_names.add(spec.name)
    extension_ids: dict[str, str] = {}
    for extension_id, created in created_by_extension_id.items():
        spec = getattr(created, "spec", None)
        if not isinstance(spec, ToolSpec) or spec.name not in effective_names:
            continue
        if spec.name in extension_ids:
            raise RuntimeContractError(
                "runtime.extension.conflict",
                f"Duplicate Tool name: {spec.name}",
            )
        extension_ids[spec.name] = extension_id
    return extension_ids
