"""Pure planning-input projection shared by all atomic Run state writers."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Literal

from lagrange_os.harness.operations.contracts import (
    OperationRecord,
    OperationRef,
)
from lagrange_os.harness.session.decision_groups import DecisionGroup
from lagrange_os.harness.session.run import TERMINAL_RUN_STATUSES
from lagrange_os.harness.session.run_state import RunState, is_guardrail_approval_operation

if TYPE_CHECKING:
    from lagrange_os.harness.session.state_port import RunControlSnapshot

PlanningEligibility = Literal[
    "terminal", "exhausted", "waiting", "resume_approval", "plan", "no_progress"
]

MAX_REJECTION_FEEDBACK_TURNS = 1
"""Extra ``next`` calls a rejection may fund before new external input is required."""


def iteration_id_for(state: RunState) -> str:
    """Allocate the next immutable input identity, including inputs skipped before dispatch.

    Input identities are never reused after a control rejection. Deriving it here keeps
    the context that carries it and the commit that counts it reading the same
    rule, so a context built for one call cannot commit another.
    """
    return f"iteration_{state.iteration_index + 1}"


def planning_eligibility(state: RunState) -> PlanningEligibility:
    """Choose ordinary advancement after the current owner completes its handoff.

    Runtime additionally checks closing, cancellation and root execution control.
    This function never grants execution permission or calls external providers.
    """
    pending_ids = {ref.operation_id for ref in state.pending_operations}
    group = state.latest_decision_group
    at_current = tuple(
        record
        for record in state.proposal_records
        if record.input_revision == state.planning_input_revision
    )
    from lagrange_os.harness.session.state_port import RunControlSnapshot

    summary = RunControlSnapshot(
        state.run_id,
        state.status,
        state.parent_run_id,
        state.trigger_action_id,
        state.profile,
        state.execution_mode,
        state.iteration_index,
        state.extension_snapshot_id,
        state.controls,
        0,
        state.planning_input_revision,
        state.planning_consumed_revision,
        state.planning_non_result_revision,
        len(state.pending_operation_records),
        inflight_operation_count(state),
        state.recovery_context is not None,
        bool(state.guardrail_review_escalations),
        sum(ref.operation_id in pending_ids for ref in state.guardrail_review_escalations),
        sum(
            decision.kind not in {"finish", "query_operation", "cancel_operation"}
            for decision in group.effective_decisions
        )
        if group
        else 0,
        len(at_current),
        bool(at_current and at_current[-1].status == "rejected"),
        state.wake_reservation,
        state.control_calls,
        bool(at_current and at_current[-1].requires_recomputation),
        sum(record.call_was_skipped for record in state.proposal_records),
        has_active_wait=state.mailbox.active_wait is not None,
        latest_signal_duplicate=bool(at_current and at_current[-1].repeats_signal),
    )
    return planning_eligibility_from_summary(summary)


def has_outstanding_responsibility(state: RunState) -> bool:
    """Count live work that can still advance the Run."""
    return bool(state.pending_operations) or inflight_operation_count(state) > 0


def inflight_operation_count(state: RunState) -> int:
    """Count canonical execution responsibilities, deduplicating Action and Operation identities.

    A terminal physical record with an unknown effect is still a responsibility
    until stop is confirmed. Approval operations do not reserve execution slots.
    The current dispatch owner separately accounts for not-yet-published calls.
    """
    identities = {
        identity
        for record in (*state.pending_operation_records, *state.terminal_operation_records)
        if (identity := responsibility_identity(record)) is not None
    }
    return len(identities)


def commit_planning_revision(before: RunState, after: RunState) -> RunState:
    """Advance input once for effective facts, excluding progress and projections.

    Call after canonical Operation arbitration, inside the state commit boundary.
    Operation-backed DecisionResults are projections, not a second input source.
    Explicit control writers can advance a revision in the same mutation; this
    function coalesces that advance with any simultaneously committed results.
    This revision counts external facts only. A `ProposalRecord` is this Run
    answering itself, so it never advances the revision. Bounded rejection feedback
    funds a self-correction retry at the same external input revision.
    """
    non_result = _restrictions(before) != _restrictions(after)
    changed = non_result or _results(before) != _results(after)
    revision = max(after.planning_input_revision, before.planning_input_revision + int(changed))
    return replace(
        after,
        planning_input_revision=revision,
        planning_non_result_revision=(
            revision if non_result else after.planning_non_result_revision
        ),
    )


def _restrictions(state: RunState) -> tuple[object, ...]:
    context = state.recovery_context
    if context is None:
        return (), (), ()
    return context.anomalies, context.execution_restrictions, context.blocked_device_ids


def _results(state: RunState) -> dict[tuple[object, ...], object]:
    facts: dict[tuple[object, ...], object] = {}
    related = state.recovery_context.affected_operation_records if state.recovery_context else ()
    records = {
        (record.ref.run_id, record.ref.operation_id): record
        for record in (
            *related,
            *state.pending_operation_records,
            *state.terminal_operation_records,
        )
    }
    for record in records.values():
        fact = operation_planning_fact(record)
        if fact is not None:
            facts[("operation", *fact[:3])] = fact[3:]
    for group in state.decision_groups:
        for decision_index, decision_fact in decision_planning_facts(group).items():
            facts[("decision", group.group_id, decision_index)] = decision_fact
    return facts


def operation_planning_fact(record: OperationRecord | None) -> tuple[object, ...] | None:
    """Project one effective canonical/overlay result, excluding progress and approval."""
    if record is None or is_guardrail_approval_operation(record.ref):
        return None
    if record.ref.status == "pending" and not (
        record.result or record.error or record.stop_confirmed or record.outcome
    ):
        return None
    return (
        record.ref.run_id,
        record.ref.operation_id,
        record.ref.dispatch_epoch,
        record.ref.status,
        record.result,
        record.error,
        record.outcome,
        record.stop_confirmed,
        record.verified_effect,
        record.app_effect_inference,
        record.device_query_read_digest,
    )


def decision_planning_facts(group: DecisionGroup | None) -> dict[int, object]:
    """Project only synchronous business results of one related DecisionGroup."""
    return (
        {
            result.decision_index: (result.status, result.result, result.error)
            for result in group.results
            if result.operation is None and result.kind != "finish" and result.status != "pending"
        }
        if group is not None
        else {}
    )


def responsibility_identity(record: OperationRecord) -> tuple[str | int, ...] | None:
    """Name one outstanding execution responsibility."""
    ref = record.ref
    if record.settlement_basis == "local_not_dispatched":
        return None
    if is_guardrail_approval_operation(ref) and ref.status != "unknown":
        return None
    if ref.kind == "tool" and not record.software_invocation_exited:
        return operation_responsibility_key(ref)
    if ref.status != "pending" and not (ref.status == "unknown" and ref.kind != "device"):
        return None
    return operation_responsibility_key(ref)


def operation_responsibility_key(operation: OperationRef) -> tuple[str | int, ...]:
    """Name the immutable index shared by an Action and its original Operation."""
    if operation.decision_group_id is not None and operation.decision_index is not None:
        return operation.decision_group_id, operation.decision_index
    return (operation.operation_id,)


def planning_eligibility_from_summary(control: RunControlSnapshot) -> PlanningEligibility:
    """Apply domain eligibility using maintained bounded scalar facts only."""
    if control.status in TERMINAL_RUN_STATUSES:
        return "terminal"
    if control.has_recovery and not control.diagnostic_execution:
        return "waiting"
    if control.has_escalations:
        required = control.inflight_operation_count + control.approval_required_capacity
        return (
            "waiting"
            if control.pending_approval_count
            or required > control.controls.max_inflight_operations_per_run
            else "resume_approval"
        )
    if control.iteration_index - control.uncalled_proposal_count >= control.controls.max_iterations:
        return "exhausted"
    if control.latest_proposal_control_invalidated:
        # Revoked output and proven uncalled input retain the original planning
        # duty. Only the latter restores the reservation's unused call budget.
        return "plan"
    if control.planning_input_revision > control.planning_consumed_revision or (
        0 < control.proposal_count <= MAX_REJECTION_FEEDBACK_TURNS
        and (control.latest_proposal_rejected or control.latest_signal_duplicate)
    ):
        return "plan"
    return (
        "waiting"
        if control.pending_operation_count
        or control.inflight_operation_count
        or control.has_active_wait
        or control.wake_reservation is not None
        else "no_progress"
    )
