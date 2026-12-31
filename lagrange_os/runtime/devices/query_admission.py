"""Canonical ordinary query scope and retained physical identity, without new authority."""

from __future__ import annotations

from typing import TYPE_CHECKING

from lagrange_os.common.serialization import to_json_dict
from lagrange_os.device_api.contracts import CapabilityExecutionContext
from lagrange_os.harness.operations.contracts import OperationRef
from lagrange_os.harness.orchestration.sub_agents import find_sub_agent_provider
from lagrange_os.harness.session.decision_groups import DecisionGroup, decision_action_id
from lagrange_os.harness.tools.device_queries import DeviceQueryContext, DeviceQueryRequest
from lagrange_os.runtime.contracts.errors import RuntimeContractError
from lagrange_os.runtime.devices.device_executor_adapter import RuntimeDeviceExecutorAdapter
from lagrange_os.runtime.runs.children import create_child_run
from lagrange_os.runtime.runs.state._recovery_reads import is_in_canonical_scope

if TYPE_CHECKING:
    from lagrange_os.runtime.facade.agent_runtime import AgentRuntime


def _denied(message: str) -> RuntimeContractError:
    return RuntimeContractError("runtime.device_query.denied", message)


def read_device_query_context(
    runtime: AgentRuntime, root_run_id: str, source_run_id: str, source_operation_id: str
) -> DeviceQueryContext:
    """Read current ordinary eligibility; stale or unavailable original bindings are denied."""
    root = runtime._control.find_snapshot(root_run_id)
    if (
        root is None
        or root.root_run_id != root_run_id
        or root.closing
        or root.ending_requested
        or root.terminal is not None
        or runtime._control.is_closing
        or not runtime._control.execution_permitted(root_run_id)
        or root.recovery_blocked
        or not is_in_canonical_scope(runtime._state_port, source_run_id, root_run_id)
    ):
        raise _denied("An executable ordinary root and its canonical device source are required.")
    record = runtime._state_port.read_operation(source_run_id, source_operation_id)
    if (
        record is None
        or record.ref.run_id != source_run_id
        or record.ref.operation_id != source_operation_id
        or record.ref.kind != "device"
        or record.ref.device_id is None
        or record.ref.status not in {"failed", "unknown"}
        or record.outcome != "unknown"
    ):
        raise _denied(
            "The original device action must be failed or unknown with an unknown effect."
        )
    original_query_adapter(runtime, root_run_id, record.ref)
    current = runtime._control.find_snapshot(root_run_id)
    if (
        current is None
        or current.generation != root.generation
        or current.closing
        or current.ending_requested
        or current.terminal is not None
        or not runtime._control.execution_permitted(root_run_id)
        or current.recovery_blocked
    ):
        raise _denied("Ordinary query generation changed while reading its original source.")
    return DeviceQueryContext(
        root_run_id,
        runtime.scene_scope.scene_id,
        runtime.scene_scope.scene_epoch,
        root.generation,
        record,
    )


def original_query_adapter(
    runtime: AgentRuntime, root_run_id: str, source: OperationRef
) -> RuntimeDeviceExecutorAdapter:
    """Resolve only an exact retained identity after the caller validates canonical scope."""
    owners = [
        call.request.control_handle
        for call in runtime._control.calls.device_query_invocations(
            source.run_id, operation_id=source.operation_id
        )
        if call.dispatched
        and call.request.device_id == source.device_id
        and call.request.dispatch_epoch == source.dispatch_epoch
    ]
    adapters = [getattr(owner, "provider", None) for owner in owners]
    if len(adapters) != 1 or not isinstance(adapters[0], RuntimeDeviceExecutorAdapter):
        raise _denied("Original physical invocation is unavailable or ambiguous.")
    adapter = adapters[0]
    original_query_execution(root_run_id, source, adapter)
    lease = runtime._control.devices.device_snapshot(adapter.device_id)
    if (
        lease is None
        or lease.run_id != root_run_id
        or lease.dispatch_epoch != source.dispatch_epoch
        or not adapter.is_connected()
        or runtime._device_resources.executor(adapter.device_id) is not adapter.executor
    ):
        raise _denied("Original physical binding changed or is disconnected.")
    return adapter


def original_query_execution(
    root_run_id: str, source: OperationRef, adapter: RuntimeDeviceExecutorAdapter
) -> CapabilityExecutionContext:
    """Match the original Action, request and context without reconstructing a binding."""
    original, context = adapter.original_request, adapter.original_context
    if (
        source.kind != "device"
        or source.device_id != adapter.device_id
        or source.decision_group_id is None
        or source.decision_index is None
        or source.dispatch_epoch is None
        or adapter.root_run_id != root_run_id
        or adapter.run_id != source.run_id
        or original is None
        or context is None
    ):
        raise _denied("Original physical execution identity is unavailable or conflicting.")
    expected = CapabilityExecutionContext(
        root_run_id,
        source.run_id,
        decision_action_id(source.decision_group_id, source.decision_index),
        source.operation_id,
        source.dispatch_epoch,
    )
    if (
        original.execution != expected
        or original.capability != source.operation_name
        or context.execution != expected
        or context.device_id != source.device_id
    ):
        raise _denied("Retained physical request conflicts with the original device Action.")
    return expected


def require_ordinary_query_lane(
    runtime: AgentRuntime,
    run_id: str,
    group: DecisionGroup,
    query: DeviceQueryRequest,
    context: DeviceQueryContext,
) -> None:
    """Verify every actual ordinary diagnostic delegate pins the same canonical source."""
    if (
        context.root_run_id != query.root_run_id
        or context.scene_id != query.scene_id
        or context.scene_epoch != query.scene_epoch
        or context.control_generation != query.control_generation
    ):
        raise _denied("Ordinary query source scope or generation changed.")
    visited: set[str] = set()
    for _ in range(runtime._scene_profile.max_child_run_depth + 1):
        local = runtime._control.find_snapshot(run_id)
        if (
            run_id in visited
            or local is None
            or local.root_run_id != query.root_run_id
            or local.generation != query.control_generation
            or not runtime._control.execution_permitted(run_id)
            or group.root_run_id != query.root_run_id
            or group.control_generation != query.control_generation
            or not group.governance_approved
        ):
            raise _denied("Ordinary query ancestry is unavailable or conflicting.")
        if run_id == query.root_run_id:
            return
        visited.add(run_id)
        run_id, group = _ordinary_parent(runtime, run_id, context)
    raise _denied("Ordinary query ancestry exceeds the admitted depth.")


def _ordinary_parent(
    runtime: AgentRuntime, run_id: str, context: DeviceQueryContext
) -> tuple[str, DecisionGroup]:
    try:
        port = runtime._state_port
        registration = port.read_registration(run_id)
        request = registration.delegate
        if request is None:
            raise _denied("Original ordinary delegation is missing.")
        provider = find_sub_agent_provider(
            runtime._components[request.parent_run_id].sub_agent_registry.list(), request.sub_agent
        )
        if (
            request.child_run_id != run_id
            or registration.header.run_id != run_id
            or registration.header.parent_run_id != request.parent_run_id
            or registration.header.trigger_action_id != request.trigger_action_id
            or request.grants
            or provider is None
            or provider.spec.execution_role != "business_diagnostics"
            or provider.spec.required_devices
            or runtime._control.is_diagnostic_run(run_id)
            or request.inputs.get("device_query_source") != to_json_dict(context)
            or create_child_run(runtime, request) != run_id
        ):
            raise _denied("Ordinary query delegation does not retain this stopped device source.")
        operation = port.read_operation(request.parent_run_id, run_id)
        group = (
            port.read_group(request.parent_run_id, operation.ref.decision_group_id)
            if operation is not None and operation.ref.decision_group_id is not None
            else None
        )
        if (
            operation is None
            or operation.ref.kind != "delegation"
            or operation.ref.run_id != request.parent_run_id
            or operation.ref.operation_id != run_id
            or operation.ref.status != "pending"
            or group is None
            or operation.ref.decision_index not in group.dispatch_started
        ):
            raise _denied("Ordinary query delegation has no matching live dispatch claim.")
        return request.parent_run_id, group
    except KeyError as error:
        raise _denied("Original ordinary delegation evidence is missing.") from error
