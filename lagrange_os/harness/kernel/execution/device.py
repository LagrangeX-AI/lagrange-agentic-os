"""Governed Device action and Entity selection execution."""

from __future__ import annotations

import inspect
from contextlib import AsyncExitStack
from dataclasses import replace

from lagrange_os.common.errors import StructuredError
from lagrange_os.common.ids import new_global_id
from lagrange_os.common.payloads import mapping_payload, runtime_error
from lagrange_os.harness.context.contracts import AgentContext
from lagrange_os.harness.devices.contracts import DeviceGrantDenied, DeviceSelection
from lagrange_os.harness.devices.interfaces import (
    RuntimeCapabilityRequest,
    RuntimeCapabilityResponse,
    RuntimeDeviceInterface,
    RuntimeDeviceResolveRequest,
)
from lagrange_os.harness.kernel.components import HarnessComponents
from lagrange_os.harness.kernel.execution.settlement import settle_execution_outcome
from lagrange_os.harness.kernel.types import ExecutionOutcome
from lagrange_os.harness.loop.decision import AgentDecision
from lagrange_os.harness.loop.payloads import DeviceActionPayload, SelectEntityPayload
from lagrange_os.harness.observability.diagnostics import RuntimeDiagnostics
from lagrange_os.harness.operations.contracts import (
    OperationRef,
    operation_outcome_is_successful,
)
from lagrange_os.harness.session.decision_groups import (
    decision_action_id,
    decision_child_id,
)
from lagrange_os.world_state import (
    ObservationSink,
    ScopedWorldStateReader,
)


async def execute_device_action(
    components: HarnessComponents,
    diagnostics: RuntimeDiagnostics,
    decision: AgentDecision,
    context: AgentContext,
    *,
    group_id: str,
    decision_index: int,
    execution_attempt: int,
) -> ExecutionOutcome:
    """Execute one capability on a governed run-selected Device."""

    del execution_attempt
    if context.world_state is None:
        return ExecutionOutcome(
            status="failed",
            not_dispatched=True,
            error=runtime_error(
                "world_state.context.unavailable",
                "Device execution requires a trusted WorldState snapshot.",
            ),
        )
    bridge = components.runtime_device_bridge
    if bridge is None:
        return ExecutionOutcome(
            status="failed",
            not_dispatched=True,
            error=runtime_error(
                "device.resolver.unavailable",
                "Runtime device resolver is unavailable.",
            ),
        )
    payload = decision.require_payload(DeviceActionPayload)
    resolution = bridge.resolve(
        RuntimeDeviceResolveRequest(
            run_id=context.run_id,
            required_capabilities=(payload.capability,),
            recovery_of=payload.recovery_of,
            device_id=payload.device_id,
        )
    )
    if not resolution.success or resolution.device is None:
        return ExecutionOutcome(
            status="failed",
            not_dispatched=True,
            error=resolution.error
            or runtime_error("device.resolve.not_found", "Device not found."),
        )
    action_id, request = _device_runtime_request(
        decision,
        context,
        group_id,
        decision_index,
        payload,
    )
    observations = components.create_observation_sink(
        action_id,
        frozenset({payload.device_id}),
    )
    return await _execute_resolved_device(components, resolution.device, request, observations)


async def _execute_resolved_device(
    components: HarnessComponents,
    device: RuntimeDeviceInterface,
    request: RuntimeCapabilityRequest,
    observations: ObservationSink,
) -> ExecutionOutcome:
    """Keep invocation, observation cleanup and settlement inside admission scope."""
    async with AsyncExitStack() as execution:
        try:
            assert request.operation is not None
            assert request.action_id is not None
            try:
                operation, device = device.prepare_operation(
                    request.operation,
                    request.action_id,
                    request=request,
                    world_state=components.world_state_reader,
                    observations=observations,
                )
            except DeviceGrantDenied as exc:
                return ExecutionOutcome(status="failed", not_dispatched=True, error=exc.error)
            request = replace(request, operation=operation)
            invocation = await execution.enter_async_context(
                components.execution_scope(
                    operation.operation_id,
                    operation,
                    operation.decision_group_id,
                    control_handle=device,
                )
            )
            response = None
            if invocation is not None:
                response = await _invoke_device_action(
                    device,
                    replace(request, results=invocation),
                    components.world_state_reader,
                    observations,
                )
        finally:
            observations.close()
        if response is None:
            outcome = ExecutionOutcome(
                status="failed",
                not_dispatched=True,
                error=runtime_error(
                    "runtime.recovery.execution_blocked", "Runtime declined execution admission."
                ),
            )
        else:
            outcome = _outcome_from_device_response(response=response)
        return settle_execution_outcome(components, outcome, invocation=invocation)


async def execute_select_entity(
    components: HarnessComponents,
    diagnostics: RuntimeDiagnostics,
    decision: AgentDecision,
    context: AgentContext,
    *,
    group_id: str,
    decision_index: int,
    execution_attempt: int,
) -> ExecutionOutcome:
    """Claim a Device and bind its existing connection to this Run."""

    del execution_attempt
    if context.world_state is None:
        return ExecutionOutcome(
            status="failed",
            error=runtime_error(
                "world_state.context.unavailable",
                "Device execution requires a trusted WorldState snapshot.",
            ),
        )
    payload = decision.require_payload(SelectEntityPayload)
    availability_error = _selection_availability_error(components, payload.device_id)
    if availability_error is not None:
        return ExecutionOutcome(status="failed", error=availability_error)
    selection_key = decision.idempotency_key or decision_child_id(group_id, decision_index)
    async with components.execution_scope(
        decision_action_id(group_id, decision_index), None, group_id
    ) as permitted:
        if not permitted:
            return settle_execution_outcome(
                components,
                ExecutionOutcome(
                    status="failed",
                    error=runtime_error(
                        "runtime.recovery.execution_blocked",
                        "Runtime declined execution admission.",
                    ),
                ),
            )
        selected = _select_and_validate_entity(
            components=components,
            context=context,
            payload=payload,
            selection_key=selection_key,
        )
        if isinstance(selected, ExecutionOutcome):
            return settle_execution_outcome(components, selected, invocation=permitted)
        return settle_execution_outcome(
            components,
            _bind_and_project_selected_entity(
                components, diagnostics, selected, context.run_id, selection_key
            ),
            invocation=permitted,
        )


def _bind_and_project_selected_entity(
    components: HarnessComponents,
    diagnostics: RuntimeDiagnostics,
    selected: DeviceSelection,
    run_id: str,
    selection_key: str,
) -> ExecutionOutcome:
    """Only confirmed local binding makes a selected device executable."""
    bridge = components.runtime_device_bridge
    error = (
        runtime_error("device.resolver.unavailable", "Runtime device bridge is unavailable.")
        if bridge is None
        else bridge.bind_device(selected.device_id, run_id=run_id)
    )
    return ExecutionOutcome(
        status="succeeded" if error is None else "failed",
        result={
            "device_id": selected.device_id,
            "request_id": selection_key,
            "runtime_status": "ready" if error is None else "failed",
        },
        error=error,
    )


def _selection_availability_error(
    components: HarnessComponents, device_id: str
) -> StructuredError | None:
    if device_id not in components.executable_device_ids:
        return runtime_error("device.scope.exceeded", "Device is outside this Run's active set.")
    bridge = components.runtime_device_bridge
    if bridge is None:
        return runtime_error("device.resolver.unavailable", "Runtime device bridge is unavailable.")
    if not bridge.device_available(device_id):
        return runtime_error(
            "device.connection.unavailable", "Device is not available for this Run."
        )
    return None


def _select_and_validate_entity(
    *,
    components: HarnessComponents,
    context: AgentContext,
    payload: SelectEntityPayload,
    selection_key: str,
) -> DeviceSelection | ExecutionOutcome:
    selection = components.entity_selector.select_entity(
        run_id=context.run_id,
        device_id=payload.device_id,
        request_id=selection_key,
        timeout_s=context.decision_constraints.call_timeout_s,
    )
    if selection.error is not None:
        return ExecutionOutcome(
            status=(
                "uncertain"
                if selection.error.code == "execution_records.selection.uncertain"
                else "failed"
            ),
            result={"request_id": selection_key, "device_id": payload.device_id},
            error=selection.error,
        )
    entity = selection.selection
    if entity is None:
        return ExecutionOutcome(
            status="failed",
            error=runtime_error(
                "entity_selection.invalid_result",
                "Entity selection succeeded without an Entity.",
            ),
        )
    if (
        entity.device_id == payload.device_id
        and entity.run_id == context.run_id
        and entity.request_id == selection_key
    ):
        return entity
    return ExecutionOutcome(
        status="failed",
        error=StructuredError(
            code="entity_selection.binding_mismatch",
            message="Selected Entity is not bound to the requested device.",
            source="harness.kernel",
            details={
                "requested_device_id": payload.device_id,
                "device_id": entity.device_id,
                "run_id": entity.run_id,
                "request_id": entity.request_id,
            },
        ),
    )


def _outcome_from_device_response(
    *,
    response: RuntimeCapabilityResponse,
) -> ExecutionOutcome:
    record = response.operation_record
    if record is not None and record.ref.status == "pending":
        return ExecutionOutcome(status="waiting", operation_record=record)
    if record is not None and record.ref.status == "succeeded":
        if not operation_outcome_is_successful(record):
            return ExecutionOutcome(status="failed", operation_record=record)
    if response.success:
        return ExecutionOutcome(
            status="succeeded",
            result=dict(response.data),
            operation_record=record,
        )
    return ExecutionOutcome(
        status="failed",
        operation_record=record,
        error=response.error,
    )


def _planned_operation(
    *,
    decision: AgentDecision,
    context: AgentContext,
    group_id: str,
    decision_index: int,
    operation_id: str,
    operation_name: str,
    target_id: str,
    target_description: str | None = None,
) -> OperationRef:
    return OperationRef(
        status="pending",
        operation_id=operation_id,
        run_id=context.run_id,
        kind="device",
        operation_name=operation_name,
        effect_question=decision.require_payload(DeviceActionPayload).effect_question,
        failure_response=decision.require_payload(DeviceActionPayload).failure_response,
        recovery_of=decision.require_payload(DeviceActionPayload).recovery_of,
        target_id=target_id,
        target_description=target_description,
        decision_group_id=group_id,
        decision_index=decision_index,
        idempotency_key=decision.idempotency_key,
    )


def _device_runtime_request(
    decision: AgentDecision,
    context: AgentContext,
    group_id: str,
    decision_index: int,
    payload: DeviceActionPayload,
) -> tuple[str, RuntimeCapabilityRequest]:
    action_id = decision_action_id(group_id, decision_index)
    operation = _planned_operation(
        decision=decision,
        context=context,
        group_id=group_id,
        decision_index=decision_index,
        operation_id=new_global_id("operation"),
        operation_name=payload.capability,
        target_id=payload.device_id,
    )
    return action_id, RuntimeCapabilityRequest(
        run_id=context.run_id,
        action_id=action_id,
        operation=operation,
        capability=payload.capability,
        params=mapping_payload(payload.params),
        constraints=dict(payload.constraints),
        timeout_s=decision.timeout_s,
        idempotency_key=decision.idempotency_key,
        correlation_id=context.iteration_id,
    )


async def _invoke_device_action(
    device: RuntimeDeviceInterface,
    request: RuntimeCapabilityRequest,
    world_state: ScopedWorldStateReader,
    observations: ObservationSink,
) -> RuntimeCapabilityResponse:
    response = device.invoke_capability(
        request,
        world_state=world_state,
        observations=observations,
    )
    if inspect.isawaitable(response):
        response = await response
    if not isinstance(response, RuntimeCapabilityResponse):
        raise TypeError("RuntimeDeviceInterface must return RuntimeCapabilityResponse.")
    return response
