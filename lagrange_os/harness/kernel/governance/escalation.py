"""Resolve whether a Guardrail escalation lets its decision proceed.

The Guardrail policy chain decides *whether* a decision may execute. When a
policy answers "not without a human", this module answers the follow-up: is
that human approval already in flight, already settled, and does it still cover
the action actually being dispatched.

Synchronous returns use the accepted operation receipt. After a pause, callbacks
and queries may have settled the approval, so resume uses current Run facts.
Starting that Operation belongs to
:mod:`lagrange_os.harness.kernel.governance.approval`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from lagrange_os.common.errors import StructuredError
from lagrange_os.common.payloads import runtime_error
from lagrange_os.harness.context.contracts import AgentContext
from lagrange_os.harness.governance.guardrails import (
    GuardrailEscalationRef,
    GuardrailEscalationRequest,
    GuardrailReviewResult,
)
from lagrange_os.harness.kernel.types import GuardrailOutcome
from lagrange_os.harness.loop.decision import AgentDecision
from lagrange_os.harness.loop.payloads import DeviceActionPayload
from lagrange_os.harness.observability.diagnostics import RuntimeDiagnostics
from lagrange_os.harness.operations.contracts import OperationRecord
from lagrange_os.harness.session.run_state import RunState, is_guardrail_approval_operation

EscalationResolution = Literal["waiting", "resolved", "denied"]


@dataclass(frozen=True)
class EscalationCandidate:
    """One decision awaiting a human approval Operation that does not exist yet."""

    decision_index: int
    decision: AgentDecision
    policy_result: GuardrailReviewResult
    request: GuardrailEscalationRequest


@dataclass(frozen=True)
class DecisionReview:
    """Outcome of reviewing one decision, before the group-level verdict."""

    status: Literal["allowed", "denied", "escalation_required"]
    decision: AgentDecision
    error: StructuredError | None = None
    policy_result: GuardrailReviewResult | None = None
    candidate: EscalationCandidate | None = None


def review_escalation(
    *,
    result: GuardrailReviewResult,
    decision: AgentDecision,
    decision_index: int,
    escalations: tuple[GuardrailEscalationRef, ...],
) -> DecisionReview:
    """Match a policy request against the already approved scopes for this group."""
    request = result.escalation_request
    if request is None:
        return DecisionReview(
            status="denied",
            decision=decision,
            error=runtime_error(
                "policy.missing_escalation_request",
                "Guardrail escalation requires escalation_request.",
            ),
            policy_result=result,
        )
    if request.kind != "approval":
        return DecisionReview(
            status="denied",
            decision=decision,
            error=StructuredError(
                code="policy.unsupported_escalation_kind",
                message=f"Unsupported guardrail escalation kind: {request.kind}",
                source="harness.guardrails",
                details={"policy_id": result.policy_id, "kind": request.kind},
            ),
            policy_result=result,
        )
    existing = _find_matching_escalation_ref(
        escalations,
        decision_index=decision_index,
        policy_id=result.policy_id,
        request_id=request.request_id,
        escalation_kind=request.kind,
    )
    if existing is not None:
        if not existing.covers_decision(decision):
            return DecisionReview(
                status="denied",
                decision=decision,
                error=approval_scope_error(),
                policy_result=result,
            )
        return DecisionReview(status="allowed", decision=decision)
    return DecisionReview(
        status="escalation_required",
        decision=decision,
        policy_result=result,
        candidate=EscalationCandidate(
            decision_index=decision_index,
            decision=decision,
            policy_result=result,
            request=request,
        ),
    )


def escalation_status(
    *,
    escalation: GuardrailEscalationRef,
    group_id: str,
    state: RunState,
) -> EscalationResolution:
    """Derive one escalation's resolution from the current canonical Operation facts."""
    record = next(
        (
            item
            for records in (state.pending_operation_records, state.terminal_operation_records)
            for item in records
            if item.ref.operation_id == escalation.operation_id
        ),
        None,
    )
    return approval_resolution(escalation, group_id, record)


def approval_resolution(
    escalation: GuardrailEscalationRef, group_id: str, record: OperationRecord | None
) -> EscalationResolution:
    """Only the confirmed outcome of this original approval can authorize its Action."""
    if record is None or not _matches_approval(escalation, group_id, record):
        return "denied"
    ref = record.ref
    if ref.status == "pending":
        return "waiting"
    if ref.status == "succeeded" and record.result.get("approved") is True:
        return "resolved"
    return "denied"


def _matches_approval(
    escalation: GuardrailEscalationRef, group_id: str, record: OperationRecord
) -> bool:
    ref = record.ref
    return (
        is_guardrail_approval_operation(ref)
        and ref.operation_id == escalation.operation_id
        and ref.decision_group_id == group_id
        and ref.decision_index == escalation.decision_index
        and ref.target_id == escalation.request_id
        and escalation.escalation_kind == "approval"
    )


def approval_denied_error(
    group_id: str,
    escalations: tuple[GuardrailEscalationRef, ...],
    records: tuple[OperationRecord, ...],
) -> StructuredError:
    """Keep a single recovery request's cause when its approval ends the child Run."""
    code = "policy.escalation_denied"
    message = "Guardrail escalation was denied or invalid."
    if len(escalations) == len(records) == 1:
        escalation, record = escalations[0], records[0]
        decision = escalation.reviewed_decision
        payload = decision.payload
        if (
            isinstance(payload, DeviceActionPayload)
            and payload.recovery_of
            and _matches_approval(escalation, group_id, record)
        ):
            return StructuredError(
                code,
                message,
                source="harness.kernel",
                details={
                    "recovery_of": payload.recovery_of,
                    "recovery_reason": decision.reason,
                    "declined": record.ref.status == "succeeded"
                    and record.result.get("approved") is False,
                    "approval_error": record.error.code if record.error else None,
                },
            )
    return runtime_error(code, message)


def approval_scope_violated(
    *,
    escalations: tuple[GuardrailEscalationRef, ...],
    reviewed_decisions: tuple[AgentDecision, ...],
) -> bool:
    """Report whether a settled approval no longer covers the decision it approved.

    Governance may rewrite an action between approval and dispatch. An approval
    that resolved against the earlier action must not authorize the new one, and
    an index that no longer exists is equally out of scope.
    """
    for escalation in escalations:
        index = escalation.decision_index
        if index >= len(reviewed_decisions) or not escalation.covers_decision(
            reviewed_decisions[index]
        ):
            return True
    return False


def denied_outcome(
    *,
    diagnostics: RuntimeDiagnostics,
    context: AgentContext,
    error: StructuredError | None,
    policy_result: GuardrailReviewResult | None,
) -> GuardrailOutcome:
    """Publish the policy denial, if any, and return the denied group verdict."""
    if policy_result is not None:
        diagnostics.emit(
            context.run_id,
            "policy_denied",
            {
                "policy_id": policy_result.policy_id,
                "reason": policy_result.reason,
            },
        )
    return GuardrailOutcome(
        status="denied",
        error=error,
    )


def approval_scope_error() -> StructuredError:
    """Return the error used when an effective action leaves its approved scope."""
    return runtime_error(
        "policy.approval_scope_changed",
        "The effective action is outside its human-approved scope.",
    )


def _find_matching_escalation_ref(
    escalations: tuple[GuardrailEscalationRef, ...],
    *,
    decision_index: int,
    policy_id: str,
    request_id: str,
    escalation_kind: str,
) -> GuardrailEscalationRef | None:
    return next(
        (
            escalation
            for escalation in escalations
            if escalation.matches(
                decision_index=decision_index,
                policy_id=policy_id,
                request_id=request_id,
                escalation_kind=escalation_kind,
            )
        ),
        None,
    )
