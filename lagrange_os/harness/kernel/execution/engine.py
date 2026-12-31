"""Governed decision execution for the Harness kernel.

This module owns per-decision dispatch after governance approval: it invokes
Tool, Device, Delegate, Human, and Finish handlers and returns normalized
ExecutionOutcome values. It does not own run-loop progression or operation
reference persistence; those stay in ``run_manager`` and the session operation
store.
"""

from __future__ import annotations

import inspect
from contextlib import nullcontext
from dataclasses import replace
from functools import partial

from lagrange_os.common.errors import StructuredError
from lagrange_os.common.ids import new_global_id
from lagrange_os.common.payloads import (
    mapping_payload,
    runtime_error,
)
from lagrange_os.common.time import now_iso
from lagrange_os.harness.context.contracts import AgentContext
from lagrange_os.harness.devices.contracts import DeviceCapabilityGrant
from lagrange_os.harness.devices.interfaces import (
    RuntimeDeviceResolver,
    RuntimeDeviceResolveRequest,
)
from lagrange_os.harness.governance.human_tasks import (
    HumanTaskProvider,
    HumanTaskRequest,
    HumanTaskResponse,
)
from lagrange_os.harness.kernel.components import HarnessComponents
from lagrange_os.harness.kernel.execution.device import (
    execute_device_action,
    execute_select_entity,
)
from lagrange_os.harness.kernel.execution.settlement import (
    bound_execution_outcome,
    settle_execution_outcome,
)
from lagrange_os.harness.kernel.execution.tool import execute_tool_call
from lagrange_os.harness.kernel.types import ExecutionOutcome
from lagrange_os.harness.loop.decision import AgentDecision
from lagrange_os.harness.loop.payloads import (
    AskHumanPayload,
    DelegatePayload,
    FinishPayload,
)
from lagrange_os.harness.observability.diagnostics import RuntimeDiagnostics
from lagrange_os.harness.operations.contracts import (
    OperationRecord,
    OperationRef,
    apply_operation_local_uncertainty,
)
from lagrange_os.harness.operations.results import InvocationResultPort
from lagrange_os.harness.operations.runtime import (
    emit_started_operation,
)
from lagrange_os.harness.orchestration.sub_agents import (
    DelegateRequest,
    DelegationNotStarted,
    DeviceRequirement,
    find_sub_agent_provider,
    validate_sub_agent_inputs,
)
from lagrange_os.harness.session.decision_groups import DecisionResult, decision_action_id
from lagrange_os.harness.session.facts import (
    ClaimDispatch,
    PutGroup,
    RunChange,
    RunChanges,
    SetEscalations,
)
from lagrange_os.harness.session.run_state import is_guardrail_approval_operation
from lagrange_os.harness.session.state_port import (
    RunDispatchPending,
    RunEvidencePending,
    RunRevisionConflict,
)

DECISION_EXECUTOR_METHODS = {
    "query_operation": "_execute_control",
    "cancel_operation": "_execute_control",
    "finish": "_execute_finish",
    "ask_human": "_execute_ask_human",
    "delegate": "_execute_delegate",
    "tool_call": "_execute_tool_call",
    "device_action": "_execute_device_action",
    "select_entity": "_execute_select_entity",
}


class ExecutionEngine:
    """Execute approved AgentDecision values through governed interfaces."""

    def __init__(self, components: HarnessComponents, diagnostics: RuntimeDiagnostics) -> None:
        self.components = components
        self.diagnostics = diagnostics

    async def execute_one(
        self,
        decision: AgentDecision,
        context: AgentContext,
        *,
        group_id: str,
        decision_index: int,
        execution_attempt: int = 0,
    ) -> ExecutionOutcome:
        """Execute one governed decision and return a normalized kernel outcome."""

        if decision.kind not in {"ask_human", "finish"} and not self.components.can_dispatch(
            context.run_id
        ):
            return self._reject_dispatch(
                decision,
                context.run_id,
                group_id,
                decision_index,
                runtime_error(
                    "runtime.recovery.execution_blocked",
                    "Execution was not dispatched because recovery is pending.",
                ),
            )
        capacity = (
            nullcontext(True)
            if decision.kind == "finish"
            else self.components.dispatch_scope(decision_action_id(group_id, decision_index))
        )
        with capacity as permitted:
            if not permitted:
                return self._reject_dispatch(
                    decision,
                    context.run_id,
                    group_id,
                    decision_index,
                    runtime_error("runtime.control_invalidated", "Action admission is closed."),
                )
            return await self._execute_reserved(
                decision, context, group_id, decision_index, execution_attempt
            )

    def _reject_dispatch(
        self,
        decision: AgentDecision,
        run_id: str,
        group_id: str,
        index: int,
        error: StructuredError,
    ) -> ExecutionOutcome:
        """Retain the local refusal only if the original Action is still unclaimed."""
        if decision.kind not in {"device_action", "tool_call", "delegate"}:
            return ExecutionOutcome(status="failed", error=error)
        state = self.components.state_port
        control = state.read_control(run_id)
        revision = control.state_revision
        group = state.read_group(run_id, group_id)
        if (
            group is None
            or not 0 <= index < len(group.effective_decisions)
            or group.effective_decisions[index] != decision
        ):
            return ExecutionOutcome(status="failed", error=error)
        if index in group.dispatch_started or any(
            result.decision_index == index
            and (result.operation is None or not is_guardrail_approval_operation(result.operation))
            for result in group.results
        ):
            raise RunDispatchPending("Original Action already has dispatch or result evidence.")
        result = DecisionResult(index, decision.kind, "failed", error=error, not_dispatched=True)
        occurred_at = now_iso()
        changes: list[RunChange] = [PutGroup(group.with_result(result, occurred_at=occurred_at))]
        if control.has_escalations:
            changes.append(SetEscalations(()))
        # The same revision must still own the index when refusal closes it.
        state.apply(
            run_id,
            RunChanges(tuple(changes), occurred_at),
            expected_revision=revision,
        )
        return ExecutionOutcome(status="failed", error=error, not_dispatched=True)

    def _ensure_action_undispatched(self, run_id: str, group_id: str, decision_index: int) -> None:
        group = self.components.state_port.read_group(run_id, group_id)
        if group is not None and (
            decision_index in group.dispatch_started
            or any(
                item.decision_index == decision_index
                and (item.operation is None or not is_guardrail_approval_operation(item.operation))
                for item in group.results
            )
        ):
            raise RunDispatchPending("Original Action already has dispatch or result evidence.")

    async def _execute_reserved(
        self,
        decision: AgentDecision,
        context: AgentContext,
        group_id: str,
        decision_index: int,
        execution_attempt: int,
    ) -> ExecutionOutcome:
        """Enter the original Action only while its handler owns dispatch capacity."""
        if decision.kind == "finish":
            finish = bound_execution_outcome(
                self._execute_finish(
                    decision,
                    context,
                    group_id=group_id,
                    decision_index=decision_index,
                    execution_attempt=execution_attempt,
                )
            )
            if not self._claim_dispatch(context.run_id, group_id, decision_index, finish=finish):
                return self._reject_dispatch(
                    decision,
                    context.run_id,
                    group_id,
                    decision_index,
                    runtime_error(
                        "runtime.control_invalidated", "Action dispatch admission is closed."
                    ),
                )
        else:
            finish = None
        method_name = DECISION_EXECUTOR_METHODS.get(decision.kind)
        if method_name is None:
            return unsupported_decision_outcome(decision)
        handler = getattr(self, method_name)
        try:
            with self.diagnostics.stage(
                context.run_id,
                "execution.dispatch",
                {
                    "action_id": decision_action_id(group_id, decision_index),
                    "kind": decision.kind,
                },
            ):
                outcome = (
                    finish
                    if finish is not None
                    else handler(
                        decision,
                        context,
                        group_id=group_id,
                        decision_index=decision_index,
                        execution_attempt=execution_attempt,
                    )
                )
                result = await _maybe_await(outcome)
            if not isinstance(result, ExecutionOutcome):
                raise TypeError("Decision executor must return ExecutionOutcome.")
            bounded = bound_execution_outcome(result)
            if bounded.not_dispatched and decision.kind in {"device_action", "tool_call"}:
                self._ensure_action_undispatched(context.run_id, group_id, decision_index)
            return bounded
        except (RunDispatchPending, RunEvidencePending, RunRevisionConflict):
            raise
        except Exception:  # noqa: BLE001 - provider exceptions must be contained.
            return ExecutionOutcome(
                status="failed",
                error=runtime_error("execution.exception", "Execution provider failed."),
            )

    def _claim_dispatch(
        self, run_id: str, group_id: str, index: int, *, finish: ExecutionOutcome | None = None
    ) -> bool:
        """Persist entry before invoking a handler under the same control barrier as sealing."""
        completed = None
        if finish is not None:
            assert finish.status == "succeeded" or finish.status == "failed"
            completed = DecisionResult(
                index, "finish", finish.status, result=finish.result, error=finish.error
            )
        with self.components.planning_scope() as control:
            if not control[2]:
                return False
            current = self.components.state_port.read_control(run_id)
            group = self.components.state_port.read_group(run_id, group_id)
            changes: list[RunChange] = []
            if group is not None and not group.governance_approved:
                changes.append(PutGroup(replace(group, governance_approved=True), reviewed=True))
            if current.has_escalations:
                changes.append(SetEscalations(()))
            changes.append(ClaimDispatch(group_id, index, completed))
            mutation = self.components.state_port.apply(
                run_id, RunChanges(tuple(changes), now_iso())
            )
        return any(
            group.group_id == group_id
            and index in group.dispatch_started
            and (previous is None or index not in previous.dispatch_started)
            for previous, group in mutation.group_changes
        )

    async def _execute_control(
        self,
        decision: AgentDecision,
        context: AgentContext,
        *,
        group_id: str,
        decision_index: int,
        execution_attempt: int,
    ) -> ExecutionOutcome:
        """Return a diagnostic receipt, never a fabricated target Operation outcome."""
        del context, execution_attempt
        async with self.components.execution_scope(
            decision_action_id(group_id, decision_index),
            None,
            group_id,
        ) as invocation:
            if invocation is None:
                return ExecutionOutcome(
                    status="failed",
                    error=runtime_error(
                        "runtime.control_invalidated", "Control Action was not dispatched."
                    ),
                )
            return settle_execution_outcome(
                self.components,
                ExecutionOutcome(
                    status="succeeded", result=self.components.control_operation(decision, group_id)
                ),
                invocation=invocation,
            )

    def _execute_finish(
        self,
        decision: AgentDecision,
        context: AgentContext,
        *,
        group_id: str,
        decision_index: int,
        execution_attempt: int,
    ) -> ExecutionOutcome:
        del context, group_id, decision_index, execution_attempt
        payload = decision.require_payload(FinishPayload)
        if payload.status == "failed":
            return ExecutionOutcome(
                status="failed",
                error=payload.error
                or runtime_error("agent.finish_failed", payload.reason or "Agent failed."),
                result=payload.to_mapping(),
            )
        return ExecutionOutcome(
            status="succeeded",
            result=dict(payload.result),
        )

    async def _execute_ask_human(
        self,
        decision: AgentDecision,
        context: AgentContext,
        *,
        group_id: str,
        decision_index: int,
        execution_attempt: int,
    ) -> ExecutionOutcome:
        del execution_attempt
        payload = decision.require_payload(AskHumanPayload)
        human_task_provider = self.components.human_task_provider
        if human_task_provider is None:
            return ExecutionOutcome(
                status="failed",
                error=runtime_error(
                    "human_task.provider_unavailable",
                    "Human task provider is unavailable.",
                ),
            )
        request_id = new_global_id("human_task")
        operation = _pending_human_operation(
            context,
            group_id,
            decision_index,
            request_id,
            payload.question,
        )
        async with self.components.execution_scope(
            operation.operation_id,
            operation,
            group_id,
            control_handle=human_task_provider,
        ) as permitted:
            if not permitted:
                return settle_execution_outcome(
                    self.components,
                    ExecutionOutcome(
                        status="failed",
                        error=runtime_error(
                            "runtime.recovery.execution_blocked",
                            "Runtime declined execution admission.",
                        ),
                    ),
                )
            start_error = self._start_operation(operation)
            if start_error is not None:
                return settle_execution_outcome(
                    self.components,
                    self._fail_started_operation(operation, start_error),
                    invocation=permitted,
                )
            request = HumanTaskRequest(
                request_id=request_id,
                operation_id=operation.operation_id,
                kind="guidance",
                run_id=context.run_id,
                reason=payload.question,
                payload={
                    "question": payload.question,
                    "options": payload.options,
                },
                correlation_id=context.iteration_id,
            )
            return self._submit_human_task(human_task_provider, request, operation, permitted)

    def _submit_human_task(
        self,
        provider: HumanTaskProvider,
        request: HumanTaskRequest,
        operation: OperationRef,
        invocation: InvocationResultPort,
    ) -> ExecutionOutcome:
        """Submit guidance and settle invalid acknowledgements inside admission."""
        try:
            response = provider.submit_task(request, results=invocation.reporter(operation))
        except (RunDispatchPending, RunEvidencePending, RunRevisionConflict):
            raise
        except Exception:
            return settle_execution_outcome(
                self.components,
                self._fail_started_operation(
                    operation,
                    runtime_error(
                        "human_task.provider_exception",
                        "HumanTaskProvider.submit_task raised an exception.",
                    ),
                ),
                invocation=invocation,
            )
        if not isinstance(response, HumanTaskResponse):
            return settle_execution_outcome(
                self.components,
                self._fail_started_operation(
                    operation,
                    runtime_error(
                        "human_task.provider_invalid_response",
                        "HumanTaskProvider.submit_task must return HumanTaskResponse.",
                    ),
                ),
                invocation=invocation,
            )
        if response.operation_id != operation.operation_id:
            return settle_execution_outcome(
                self.components,
                self._fail_started_operation(
                    operation,
                    runtime_error(
                        "human_task.provider_identity_mismatch",
                        "HumanTaskProvider must echo HumanTaskRequest.operation_id.",
                    ),
                ),
                invocation=invocation,
            )
        return settle_execution_outcome(
            self.components,
            ExecutionOutcome(status="waiting", operation=operation),
            invocation=invocation,
        )

    async def _execute_delegate(
        self,
        decision: AgentDecision,
        context: AgentContext,
        *,
        group_id: str,
        decision_index: int,
        execution_attempt: int,
    ) -> ExecutionOutcome:
        del execution_attempt
        payload = decision.require_payload(DelegatePayload)
        provider = find_sub_agent_provider(
            self.components.sub_agent_registry.list(),
            payload.sub_agent,
        )
        if provider is None:
            return ExecutionOutcome(
                status="failed",
                error=runtime_error(
                    "delegate.not_available",
                    f"Delegate target not available: {payload.sub_agent}",
                ),
            )
        invalid_inputs = validate_sub_agent_inputs(payload.inputs, provider.spec.input_schema)
        if invalid_inputs is not None:
            return ExecutionOutcome(
                status="failed",
                error=runtime_error("delegate.invalid_inputs", invalid_inputs),
            )
        grant_error = _delegate_grant_error(
            context=context,
            required_devices=provider.spec.required_devices,
            grants=payload.grants,
            device_resolver=self.components.runtime_device_bridge,
        )
        if grant_error is not None:
            return ExecutionOutcome(status="failed", error=grant_error)
        child_run_id = new_global_id("run")
        operation = _pending_delegation_operation(
            decision,
            context,
            group_id,
            decision_index,
            child_run_id,
            payload.sub_agent,
        )
        async with self.components.execution_scope(
            operation.operation_id, operation, group_id
        ) as permitted:
            if not permitted:
                return self._reject_dispatch(
                    decision,
                    context.run_id,
                    group_id,
                    decision_index,
                    runtime_error(
                        "runtime.control_invalidated",
                        "Original Action admission is no longer current.",
                    ),
                )
            start_error = self._start_operation(operation)
            if start_error is not None:
                return settle_execution_outcome(
                    self.components,
                    self._fail_started_operation(operation, start_error),
                    invocation=permitted,
                )
            request = DelegateRequest(
                parent_run_id=context.run_id,
                child_run_id=child_run_id,
                trigger_action_id=decision_action_id(group_id, decision_index),
                sub_agent=payload.sub_agent,
                goal=payload.goal,
                inputs=mapping_payload(payload.inputs),
                timeout_s=decision.timeout_s,
                grants=payload.grants,
            )
            return self._create_delegate_child(request, operation, permitted)

    def _create_delegate_child(
        self,
        request: DelegateRequest,
        operation: OperationRef,
        invocation: InvocationResultPort,
    ) -> ExecutionOutcome:
        """Create the requested child and settle its identity acknowledgement."""
        emit = partial(
            self.diagnostics.delegate_stage,
            request.parent_run_id,
            request.trigger_action_id,
            request.child_run_id,
            "create_child",
            call_id=invocation.call_id,
        )
        emit("entered")
        try:
            accepted = self.components.create_child_run(request)
        except DelegationNotStarted as refused:
            emit("not_started", error=refused)
            if refused.child_run_id != request.child_run_id:
                raise ValueError(
                    "Delegation refusal changed its original child identity."
                ) from refused
            record = OperationRecord(
                ref=replace(operation, status="failed", updated_at=now_iso()),
                error=refused.error,
                outcome="none",
                stop_confirmed=True,
            )
            outcome = ExecutionOutcome(
                status="failed", operation_record=record, error=refused.error
            )
        except (RunEvidencePending, RunRevisionConflict) as pending:
            emit("unconfirmed", error=pending)
            raise
        except Exception as exc:  # noqa: BLE001 - the real owner failed without a child acknowledgement.
            emit("exception", error=exc)
            emit("local_uncertainty_requested")
            outcome = self._fail_started_operation(
                operation,
                StructuredError(
                    "delegate.start_failed",
                    "Child Run intake did not return its acknowledgement.",
                    source="harness.kernel",
                    details={
                        "stage": "create_child",
                        "call_id": invocation.call_id,
                        "exception_type": type(exc).__name__,
                    },
                ),
            )
        else:
            if accepted == request.child_run_id:
                emit("returned")
                outcome = ExecutionOutcome(status="waiting", operation=operation)
            else:
                emit("identity_mismatch")
                emit("local_uncertainty_requested")
                outcome = self._fail_started_operation(
                    operation,
                    runtime_error(
                        "delegate.child_identity_mismatch",
                        "Runtime child owner must echo DelegateRequest.child_run_id.",
                    ),
                )
        return settle_execution_outcome(self.components, outcome, invocation=invocation)

    async def _execute_tool_call(
        self,
        decision: AgentDecision,
        context: AgentContext,
        *,
        group_id: str,
        decision_index: int,
        execution_attempt: int,
    ) -> ExecutionOutcome:
        return await execute_tool_call(
            self.components,
            self.diagnostics,
            decision,
            context,
            group_id=group_id,
            decision_index=decision_index,
            execution_attempt=execution_attempt,
        )

    async def _execute_device_action(
        self,
        decision: AgentDecision,
        context: AgentContext,
        *,
        group_id: str,
        decision_index: int,
        execution_attempt: int,
    ) -> ExecutionOutcome:
        return await execute_device_action(
            self.components,
            self.diagnostics,
            decision,
            context,
            group_id=group_id,
            decision_index=decision_index,
            execution_attempt=execution_attempt,
        )

    async def _execute_select_entity(
        self,
        decision: AgentDecision,
        context: AgentContext,
        *,
        group_id: str,
        decision_index: int,
        execution_attempt: int,
    ) -> ExecutionOutcome:
        return await execute_select_entity(
            self.components,
            self.diagnostics,
            decision,
            context,
            group_id=group_id,
            decision_index=decision_index,
            execution_attempt=execution_attempt,
        )

    def _waiting_on_operation(self, operation: OperationRef) -> ExecutionOutcome:
        error = self._start_operation(operation)
        if error is not None:
            return ExecutionOutcome(status="failed", error=error)
        return ExecutionOutcome(status="waiting", operation=operation)

    def _start_operation(self, operation: OperationRef) -> StructuredError | None:
        return emit_started_operation(
            operation=operation,
            diagnostics=self.diagnostics,
        )

    def _fail_started_operation(
        self,
        operation: OperationRef,
        error: StructuredError,
    ) -> ExecutionOutcome:
        transition = apply_operation_local_uncertainty(
            OperationRecord(ref=operation), updated_at=now_iso()
        )
        record = transition.record
        return ExecutionOutcome(
            status="failed",
            operation_record=record,
            error=error,
        )


def _pending_human_operation(
    context: AgentContext,
    group_id: str,
    decision_index: int,
    request_id: str,
    question: str,
) -> OperationRef:
    return OperationRef(
        status="pending",
        operation_id=new_global_id("operation"),
        run_id=context.run_id,
        kind="human_task",
        operation_name="ask_human",
        target_id=request_id,
        target_description=question,
        decision_group_id=group_id,
        decision_index=decision_index,
        idempotency_key=request_id,
    )


def _pending_delegation_operation(
    decision: AgentDecision,
    context: AgentContext,
    group_id: str,
    decision_index: int,
    child_run_id: str,
    sub_agent: str,
) -> OperationRef:
    return OperationRef(
        status="pending",
        operation_id=child_run_id,
        run_id=context.run_id,
        kind="delegation",
        operation_name=sub_agent,
        target_id=child_run_id,
        decision_group_id=group_id,
        decision_index=decision_index,
        idempotency_key=decision.idempotency_key,
    )


def _delegate_grant_error(
    *,
    context: AgentContext,
    required_devices: tuple[DeviceRequirement, ...],
    grants: tuple[DeviceCapabilityGrant, ...],
    device_resolver: RuntimeDeviceResolver | None,
) -> StructuredError | None:
    if context.world_state is None:
        if not required_devices and not grants:
            return None
        return runtime_error(
            "world_state.context.unavailable",
            "Device delegation requires a trusted WorldState snapshot.",
        )
    entities_by_device_id = {device.device_id: device for device in context.run_devices}
    for grant in grants:
        entity = entities_by_device_id.get(grant.device_id)
        if entity is None or entity.runtime_status != "ready":
            return runtime_error(
                "delegate.grant.entity_not_initialized",
                f"Delegate grant requires an initialized Entity: {grant.device_id}",
            )
        entity_capabilities = {item.name for item in entity.capabilities}
        if not set(grant.capabilities).issubset(entity_capabilities):
            return runtime_error(
                "delegate.grant.capability_unavailable",
                f"Delegate grant exceeds Entity capabilities: {grant.device_id}",
            )
        if (
            device_resolver is None
            or not device_resolver.resolve(
                RuntimeDeviceResolveRequest(
                    run_id=context.run_id,
                    device_id=grant.device_id,
                    required_capabilities=grant.capabilities,
                )
            ).success
        ):
            return runtime_error(
                "delegate.grant.scope_exceeded",
                f"Delegate grant exceeds the current Run device scope: {grant.device_id}",
            )
    for requirement in required_devices:
        matched_count = 0
        for grant in grants:
            entity = entities_by_device_id[grant.device_id]
            if entity.device_type != requirement.device_type:
                continue
            if not set(requirement.capabilities).issubset(grant.capabilities):
                continue
            matched_count += 1
        if matched_count < requirement.count:
            return StructuredError(
                code="delegate.grant.requirement_unsatisfied",
                message=(
                    "Delegate grants do not satisfy the required device group: "
                    f"{requirement.device_type}"
                ),
                source="harness.kernel",
                details={
                    "device_type": requirement.device_type,
                    "required_count": requirement.count,
                    "matched_count": matched_count,
                    "required_capabilities": requirement.capabilities,
                },
            )
    return None


async def _maybe_await(value: object) -> object:
    if inspect.isawaitable(value):
        return await value
    return value


def unsupported_decision_outcome(decision: AgentDecision) -> ExecutionOutcome:
    return ExecutionOutcome(
        status="failed",
        error=runtime_error(
            "policy.unsupported_decision",
            f"Unsupported decision kind: {decision.kind}",
        ),
    )
