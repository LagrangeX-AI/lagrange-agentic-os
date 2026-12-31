"""Start and settle the human approval Operation a Guardrail escalation needs.

Once :mod:`lagrange_os.harness.kernel.governance.escalation` has decided that a
decision needs a new human approval, the remainder is an Operation lifecycle
problem: admit it, register a canonical Operation bound to the reviewed
decision, hand the task to its provider, and make sure every failure after
registration preserves the original Operation until a trustworthy result
settles its responsibility.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace

from lagrange_os.common.errors import StructuredError
from lagrange_os.common.ids import new_global_id
from lagrange_os.common.payloads import runtime_error
from lagrange_os.common.serialization import to_json_dict
from lagrange_os.common.time import now_iso
from lagrange_os.harness.context.contracts import AgentContext
from lagrange_os.harness.governance.guardrails import GuardrailEscalationRef
from lagrange_os.harness.governance.human_tasks import (
    ApprovalRequest,
    HumanTaskResponse,
)
from lagrange_os.harness.kernel.components import HarnessComponents
from lagrange_os.harness.kernel.execution.settlement import settle_execution_outcome
from lagrange_os.harness.kernel.governance.escalation import (
    EscalationCandidate,
    approval_denied_error,
    approval_resolution,
    denied_outcome,
)
from lagrange_os.harness.kernel.types import ExecutionOutcome, GuardrailOutcome
from lagrange_os.harness.loop.payloads import DeviceActionPayload
from lagrange_os.harness.loop.proposal import proposal_action_digest
from lagrange_os.harness.observability.diagnostics import RuntimeDiagnostics
from lagrange_os.harness.operations.contracts import (
    OperationRecord,
    OperationRef,
    apply_operation_local_uncertainty,
    apply_operation_update,
)
from lagrange_os.harness.operations.results import InvocationResultPort
from lagrange_os.harness.operations.runtime import emit_started_operation
from lagrange_os.harness.session.decision_groups import DecisionGroup, decision_action_id
from lagrange_os.harness.session.facts import RegisterApproval
from lagrange_os.harness.session.state_port import RunEvidencePending, RunRevisionConflict


@dataclass(frozen=True)
class _ApprovalStart:
    """Result of submitting one Guardrail approval Operation."""

    association: GuardrailEscalationRef
    resolved: bool = False


def build_escalation_outcome(
    *,
    components: HarnessComponents,
    diagnostics: RuntimeDiagnostics,
    group: DecisionGroup,
    context: AgentContext,
    escalations: tuple[GuardrailEscalationRef, ...],
    candidates: tuple[EscalationCandidate, ...],
) -> GuardrailOutcome:
    """Start approval Operations for candidates; skip pausing when all resolve synchronously."""
    updated_escalations = escalations
    pending_ids: list[str] = []
    for candidate in candidates:
        started = _start_approval_operation(
            components=components,
            diagnostics=diagnostics,
            candidate=candidate,
            group=group,
            context=context,
        )
        if isinstance(started, StructuredError):
            return denied_outcome(
                diagnostics=diagnostics,
                context=context,
                error=started,
                policy_result=candidate.policy_result,
            )
        association = started.association
        updated_escalations += (association,)
        if not started.resolved:
            pending_ids.append(association.operation_id)
        diagnostics.emit(
            context.run_id,
            "escalation_requested",
            {
                "policy_id": association.policy_id,
                "reason": candidate.policy_result.reason,
                "kind": association.escalation_kind,
                "request_id": association.request_id,
                "operation_id": association.operation_id,
            },
        )
    if not pending_ids:
        return GuardrailOutcome(
            status="allowed",
            group=group,
            escalation_refs=updated_escalations,
        )
    diagnostics.emit(
        context.run_id,
        "guardrail_review_paused",
        {
            "decision_group_id": group.group_id,
            "operation_ids": tuple(pending_ids),
        },
    )
    return GuardrailOutcome(
        status="escalation_required",
        group=group,
        escalation_refs=updated_escalations,
    )


def _start_approval_operation(
    *,
    components: HarnessComponents,
    diagnostics: RuntimeDiagnostics,
    candidate: EscalationCandidate,
    group: DecisionGroup,
    context: AgentContext,
) -> _ApprovalStart | StructuredError:
    """Admit and start the currently supported approval escalation operation."""

    if components.human_task_provider is None:
        return runtime_error(
            "human_task.provider_unavailable",
            "Human task provider is unavailable for Guardrail approval.",
        )
    if not components.can_dispatch(context.run_id):
        return runtime_error(
            "runtime.recovery_pending",
            "Run dispatch is paused for anomaly recovery.",
        )
    with components.dispatch_scope(f"approval:{candidate.request.request_id}") as permitted:
        if not permitted:
            return runtime_error("runtime.control_invalidated", "Approval admission is closed.")
        return _submit_approval_operation(components, diagnostics, candidate, group, context)


def _submit_approval_operation(
    components: HarnessComponents,
    diagnostics: RuntimeDiagnostics,
    candidate: EscalationCandidate,
    group: DecisionGroup,
    context: AgentContext,
) -> _ApprovalStart | StructuredError:
    """Create and submit the original approval under its reserved dispatch capacity."""
    operation = _approval_operation_ref(candidate=candidate, group=group, context=context)
    association = GuardrailEscalationRef(
        operation_id=operation.operation_id,
        escalation_kind=candidate.request.kind,
        decision_index=candidate.decision_index,
        policy_id=candidate.policy_result.policy_id,
        request_id=candidate.request.request_id,
        reviewed_decision=deepcopy(candidate.decision),
    )
    approval = RegisterApproval(operation, association, group)
    request = _approval_request(candidate, group, context, operation)
    with components.execution_scope(
        approval, request=to_json_dict(request), control_handle=components.human_task_provider
    ) as invocation:
        if invocation is None:
            return runtime_error(
                "runtime.recovery.execution_blocked", "Runtime declined execution admission."
            )
        return _dispatch_approval(
            components=components,
            diagnostics=diagnostics,
            approval=approval,
            request=request,
            invocation=invocation,
        )


def _approval_operation_ref(
    *,
    candidate: EscalationCandidate,
    group: DecisionGroup,
    context: AgentContext,
) -> OperationRef:
    """Build the canonical approval Operation identity before any provider call."""
    request = candidate.request
    return OperationRef(
        status="pending",
        operation_id=new_global_id("operation"),
        run_id=context.run_id,
        kind="approval",
        operation_name="guardrail_approval",
        target_id=request.request_id,
        target_description=candidate.policy_result.reason,
        decision_group_id=group.group_id,
        decision_index=candidate.decision_index,
        idempotency_key=request.request_id,
    )


def _dispatch_approval(
    *,
    components: HarnessComponents,
    diagnostics: RuntimeDiagnostics,
    approval: RegisterApproval,
    request: ApprovalRequest,
    invocation: InvocationResultPort,
) -> _ApprovalStart | StructuredError:
    """Invoke only after the exact canonical approval association and dispatch intent."""
    operation = approval.operation
    provider = components.human_task_provider
    assert provider is not None
    emit_started_operation(operation=operation, diagnostics=diagnostics)
    response: HumanTaskResponse | None = None
    terminal_record: OperationRecord | None = None
    try:
        response = provider.submit_task(request, results=invocation.reporter(operation))
    except (RunEvidencePending, RunRevisionConflict):
        raise
    except Exception:
        error: StructuredError | None = runtime_error(
            "human_task.provider_exception", "HumanTaskProvider.submit_task raised an exception."
        )
    else:
        error = _approval_response_error(response, operation)
        if error is None:
            assert response is not None
            terminal_record, error = _synchronous_approval_record(operation, response, invocation)
    if error is not None:
        _fail_started_operation(components, operation, error, invocation=invocation)
        return error
    if terminal_record is not None:
        denial = _settle_approval_outcome(components, approval, terminal_record, invocation)
        if denial is not None:
            return denial
        return _ApprovalStart(approval.association, resolved=True)
    settle_execution_outcome(
        components, ExecutionOutcome(status="waiting", operation=operation), invocation=invocation
    )
    return _ApprovalStart(approval.association, resolved=False)


def _approval_response_error(response: object, operation: OperationRef) -> StructuredError | None:
    if not isinstance(response, HumanTaskResponse):
        return runtime_error(
            "human_task.provider_invalid_response",
            "HumanTaskProvider.submit_task must return HumanTaskResponse.",
        )
    if response.operation_id != operation.operation_id:
        return runtime_error(
            "human_task.provider_identity_mismatch",
            "HumanTaskProvider must echo ApprovalRequest.operation_id.",
        )
    outcome = response.outcome
    if outcome is not None and (
        outcome.run_id != operation.run_id
        or outcome.kind != operation.kind
        or outcome.dispatch_epoch not in (None, operation.dispatch_epoch)
    ):
        return runtime_error(
            "human_task.provider_outcome_invalid",
            "HumanTaskResponse.outcome must match the original Run and Operation epoch.",
        )
    return None


def _synchronous_approval_record(
    operation: OperationRef,
    response: HumanTaskResponse,
    invocation: InvocationResultPort,
) -> tuple[OperationRecord | None, StructuredError | None]:
    reported = getattr(invocation, "reported_record", None)
    if isinstance(reported, OperationRecord) and reported.ref.status not in {"pending", "running"}:
        if response.outcome is not None and response.outcome.status != reported.ref.status:
            return None, runtime_error(
                "human_task.provider_outcome_conflict",
                "HumanTaskResponse.outcome conflicts with reported approval status.",
            )
        return reported, None
    outcome = response.outcome
    if outcome is None or outcome.status in {"pending", "running"}:
        return None, None
    normalized = (
        replace(outcome, dispatch_epoch=operation.dispatch_epoch)
        if outcome.dispatch_epoch is None
        else outcome
    )
    try:
        transition = apply_operation_update(OperationRecord(ref=operation), normalized)
    except ValueError as exc:
        return None, runtime_error("human_task.provider_outcome_invalid", str(exc))
    if transition.status in {"conflict", "rejected"}:
        return None, runtime_error(
            "human_task.provider_outcome_invalid",
            "HumanTaskResponse.outcome failed Operation transition.",
        )
    return transition.record, None


def _settle_approval_outcome(
    components: HarnessComponents,
    approval: RegisterApproval,
    terminal_record: OperationRecord,
    invocation: InvocationResultPort,
) -> StructuredError | None:
    """Choose the confirmed outcome after arbitration with any concurrent callback."""
    settled = settle_execution_outcome(
        components,
        ExecutionOutcome(
            status="succeeded" if terminal_record.ref.status == "succeeded" else "failed",
            operation_record=terminal_record,
            error=terminal_record.error,
        ),
        invocation=invocation,
    )
    resolution = approval_resolution(
        approval.association, approval.group.group_id, settled.operation_record
    )
    if resolution == "resolved":
        return None
    return approval_denied_error(
        approval.group.group_id,
        (approval.association,),
        (settled.operation_record,) if settled.operation_record else (),
    )


def _fail_started_operation(
    components: HarnessComponents,
    operation: OperationRef,
    error: StructuredError,
    *,
    invocation: InvocationResultPort,
) -> None:
    record = apply_operation_local_uncertainty(
        OperationRecord(ref=operation), updated_at=now_iso()
    ).record
    settle_execution_outcome(
        components,
        ExecutionOutcome(
            status="failed",
            operation_record=record,
            error=error,
        ),
        invocation=invocation,
    )


def _approval_request(
    candidate: EscalationCandidate,
    group: DecisionGroup,
    context: AgentContext,
    operation: OperationRef,
) -> ApprovalRequest:
    """Capture the reviewed decision and policy in the approval request."""
    request = candidate.request
    return ApprovalRequest(
        request_id=request.request_id,
        operation_id=operation.operation_id,
        kind="approval",
        run_id=context.run_id,
        deadline_at=(
            candidate.decision.payload.approval_deadline_at
            if isinstance(candidate.decision.payload, DeviceActionPayload)
            else None
        ),
        reason=candidate.policy_result.reason,
        payload={
            **dict(request.payload),
            "policy_id": candidate.policy_result.policy_id,
            "escalation_kind": request.kind,
            "decision_group_id": group.group_id,
            "decision_index": candidate.decision_index,
            "action_id": decision_action_id(group.group_id, candidate.decision_index),
            "input_revision": context.planning_input_revision,
            "proposal_digest": proposal_action_digest(
                context.run_id,
                context.iteration_id,
                context.planning_input_revision,
                group.decisions[candidate.decision_index].to_event_payload(),
            ),
            "reviewed_decision": deepcopy(candidate.decision.to_event_payload()),
        },
        correlation_id=context.iteration_id,
    )
