"""Governed Tool decision execution."""

from __future__ import annotations

import inspect
from dataclasses import dataclass, replace
from typing import Literal

from lagrange_os.common.errors import StructuredError
from lagrange_os.common.evidence_limits import (
    MAX_EXECUTION_OUTPUT_BYTES,
    EvidenceLimitError,
    evidence_size,
)
from lagrange_os.common.ids import new_global_id
from lagrange_os.common.payloads import error_payload, mapping_payload, runtime_error
from lagrange_os.common.serialization import to_json_value
from lagrange_os.harness.context.contracts import AgentContext
from lagrange_os.harness.kernel.components import HarnessComponents
from lagrange_os.harness.kernel.execution.settlement import settle_execution_outcome
from lagrange_os.harness.kernel.types import ExecutionOutcome
from lagrange_os.harness.loop.decision import AgentDecision
from lagrange_os.harness.loop.payloads import ToolCallPayload
from lagrange_os.harness.observability.diagnostics import RuntimeDiagnostics
from lagrange_os.harness.operations.contracts import (
    OperationRecord,
    OperationRef,
    OperationStatusUpdate,
    apply_operation_local_uncertainty,
    apply_operation_update,
)
from lagrange_os.harness.operations.results import InvocationResultPort
from lagrange_os.harness.operations.runtime import emit_started_operation
from lagrange_os.harness.session.decision_groups import (
    decision_action_id,
    decision_child_id,
)
from lagrange_os.harness.session.state_port import RunEvidencePending, RunRevisionConflict
from lagrange_os.harness.tools.contracts import ToolRequest, ToolResponse, ToolSpec
from lagrange_os.harness.tools.interfaces import ToolProvider, ToolRuntimeDeps


async def execute_tool_call(
    components: HarnessComponents,
    diagnostics: RuntimeDiagnostics,
    decision: AgentDecision,
    context: AgentContext,
    *,
    group_id: str,
    decision_index: int,
    execution_attempt: int,
) -> ExecutionOutcome:
    """Execute one governed Tool call and normalize its outcome."""

    del execution_attempt
    tool = _governed_tool(components, decision.require_payload(ToolCallPayload).tool_name)
    if isinstance(tool, ExecutionOutcome):
        return tool
    spec = tool.spec
    operation = (
        OperationRef.pending(
            operation_id=new_global_id("operation"),
            run_id=context.run_id,
            kind="tool",
            operation_name=spec.name,
            target_id=spec.name,
            decision_group_id=group_id,
            decision_index=decision_index,
            idempotency_key=decision.idempotency_key,
        )
        if spec.result_mode == "async"
        else None
    )
    execution_id = (
        operation.operation_id
        if operation is not None
        else decision_action_id(group_id, decision_index)
    )
    async with components.execution_scope(
        execution_id,
        operation,
        group_id,
        control_handle=tool,
    ) as permitted:
        if not permitted:
            return _declined_tool_admission(components)
        scope = _ToolOutcomeScope(
            diagnostics, spec, context.run_id, group_id, decision_index, operation
        )
        diagnostics.emit(
            context.run_id,
            "tool_started",
            {"tool_name": spec.name, "group_id": group_id, "decision_index": decision_index},
        )
        if operation is not None:
            start_error = emit_started_operation(operation=operation, diagnostics=diagnostics)
            if start_error is not None:
                return settle_execution_outcome(
                    components, _failed_tool_outcome(scope, start_error), invocation=permitted
                )
        request = _tool_request(
            decision=decision,
            context=context,
            group_id=group_id,
            decision_index=decision_index,
            operation_id=operation.operation_id if operation is not None else None,
            call_id=permitted.call_id,
        )
        runtime_deps = _tool_runtime_deps(components, permitted, request, operation, spec)
        try:
            response = await _invoke_tool(tool, request, context, runtime_deps)
        except (RunEvidencePending, RunRevisionConflict):
            raise
        except Exception:  # noqa: BLE001 - provider failure does not settle accepted async work.
            outcome = _failed_tool_outcome(
                scope,
                runtime_error("execution.exception", "Tool provider invocation failed."),
                status="unknown",
            )
        else:
            outcome = _outcome_from_tool_response(scope=scope, response=response)
        return settle_execution_outcome(components, outcome, invocation=permitted)


def _tool_runtime_deps(
    components: HarnessComponents,
    invocation: InvocationResultPort,
    request: ToolRequest,
    operation: OperationRef | None,
    spec: ToolSpec,
) -> ToolRuntimeDeps:
    return ToolRuntimeDeps(
        world_state=components.world_state_reader,
        results=invocation.reporter(operation) if operation is not None else None,
        device_queries=invocation.device_queries(request) if spec.device_query else None,
    )


def _declined_tool_admission(components: HarnessComponents) -> ExecutionOutcome:
    """Settle admission rejection without starting or failing an Operation."""
    return settle_execution_outcome(
        components,
        ExecutionOutcome(
            status="failed",
            not_dispatched=True,
            error=runtime_error(
                "runtime.recovery.execution_blocked",
                "Runtime declined execution admission.",
            ),
        ),
    )


def _governed_tool(
    components: HarnessComponents,
    tool_name: str,
) -> ToolProvider | ExecutionOutcome:
    tool = find_tool(components.tool_registry.list(), tool_name)
    if tool is None:
        return ExecutionOutcome(
            status="failed",
            not_dispatched=True,
            error=runtime_error(
                "tool.not_available",
                f"Tool is not available for governed execution: {tool_name}",
            ),
        )
    return tool


def _tool_request(
    *,
    decision: AgentDecision,
    context: AgentContext,
    group_id: str,
    decision_index: int,
    operation_id: str | None,
    call_id: str,
) -> ToolRequest:
    payload = decision.require_payload(ToolCallPayload)
    return ToolRequest(
        run_id=context.run_id,
        call_id=call_id,
        tool_name=payload.tool_name,
        arguments=mapping_payload(payload.arguments),
        operation_id=operation_id,
        correlation_id=context.iteration_id,
        idempotency_key=decision.idempotency_key,
        timeout_s=decision.timeout_s,
        metadata={
            "action_id": decision_action_id(group_id, decision_index),
            "decision_id": decision_child_id(group_id, decision_index),
        },
    )


def find_tool(tools: tuple[ToolProvider, ...], name: str) -> ToolProvider | None:
    """Return the registered Tool with the requested canonical name."""

    for tool in tools:
        if tool.spec.name == name:
            return tool
    return None


def validate_tool_response_contract(
    *,
    spec: ToolSpec,
    response: ToolResponse,
    expected_operation_id: str | None = None,
) -> StructuredError | None:
    """Validate Tool response lifecycle against its declared result mode."""

    if spec.result_mode == "sync" and response.operation_id is not None:
        return StructuredError(
            code="tool.response.result_mode_mismatch",
            message="sync ToolSpec.result_mode cannot return an operation.",
            source="harness.kernel",
            details={"tool_name": spec.name, "result_mode": spec.result_mode},
        )
    if spec.result_mode == "async" and response.success and response.operation_id is None:
        return StructuredError(
            code="tool.response.result_mode_mismatch",
            message="async ToolSpec.result_mode requires an operation on success.",
            source="harness.kernel",
            details={"tool_name": spec.name, "result_mode": spec.result_mode},
        )
    if (
        spec.result_mode == "async"
        and response.success
        and response.operation_id != expected_operation_id
    ):
        return StructuredError(
            code="tool.response.operation_identity_mismatch",
            message="Async Tool must echo ToolRequest.operation_id.",
            source="harness.kernel",
            details={"tool_name": spec.name},
        )
    return None


@dataclass(frozen=True)
class _ToolOutcomeScope:
    diagnostics: RuntimeDiagnostics
    spec: ToolSpec
    run_id: str
    group_id: str
    decision_index: int
    operation: OperationRef | None


def _outcome_from_tool_response(
    *,
    scope: _ToolOutcomeScope,
    response: ToolResponse,
) -> ExecutionOutcome:
    operation = scope.operation
    contract_error = validate_tool_response_contract(
        spec=scope.spec,
        response=response,
        expected_operation_id=(operation.operation_id if operation is not None else None),
    )
    if contract_error is not None:
        return _failed_tool_outcome(scope, contract_error, status="unknown")
    payload = {"result": to_json_value(response.data), "error": to_json_value(response.error)}
    output_error = None
    if evidence_size(payload) > MAX_EXECUTION_OUTPUT_BYTES:
        details = EvidenceLimitError(payload, MAX_EXECUTION_OUTPUT_BYTES).details()
        output_error = StructuredError(
            code="execution.output_limit",
            message="Execution output exceeded its retained evidence budget.",
            details=details,
        )
        response = replace(
            response,
            data={"evidence_omitted": details},
            error=None if response.success else output_error,
        )
    if response.success:
        outcome = _successful_tool_outcome(scope, response)
    else:
        assert response.error is not None
        outcome = _failed_tool_outcome(scope, response.error)
    return (
        replace(outcome, status="failed", result=dict(response.data), error=output_error)
        if output_error is not None
        else outcome
    )


def _failed_tool_outcome(
    scope: _ToolOutcomeScope,
    error: StructuredError,
    *,
    status: Literal["failed", "unknown"] = "failed",
) -> ExecutionOutcome:
    scope.diagnostics.emit(
        scope.run_id,
        "tool_failed",
        {
            "tool_name": scope.spec.name,
            "error": error_payload(error),
            "group_id": scope.group_id,
            "decision_index": scope.decision_index,
        },
    )
    if scope.operation is None:
        return ExecutionOutcome(status="failed", error=error)
    initial = OperationRecord(ref=scope.operation)
    if status == "unknown":
        record = apply_operation_local_uncertainty(initial).record
    else:
        record = apply_operation_update(
            initial,
            OperationStatusUpdate(
                run_id=initial.ref.run_id,
                operation_id=initial.ref.operation_id,
                kind="tool",
                status="failed",
                error=error,
            ),
        ).record
    return ExecutionOutcome(status="failed", operation_record=record, error=error)


def _successful_tool_outcome(
    scope: _ToolOutcomeScope,
    response: ToolResponse,
) -> ExecutionOutcome:
    scope.diagnostics.emit(
        scope.run_id,
        "tool_succeeded",
        {
            "tool_name": scope.spec.name,
            "data": dict(response.data),
            "group_id": scope.group_id,
            "decision_index": scope.decision_index,
        },
    )
    if response.operation_id is not None:
        assert scope.operation is not None
        return ExecutionOutcome(status="waiting", operation=scope.operation)
    return ExecutionOutcome(status="succeeded", result=dict(response.data))


async def _invoke_tool(
    tool: ToolProvider,
    request: ToolRequest,
    context: AgentContext,
    deps: ToolRuntimeDeps,
) -> ToolResponse:
    response = tool.invoke_tool(request, context, deps)
    if inspect.isawaitable(response):
        response = await response
    if not isinstance(response, ToolResponse):
        raise TypeError("ToolProvider must return ToolResponse.")
    return response
