"""Proposal admission as finite intents over version-fenced current facts."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import timedelta

from lagrange_os.common.errors import StructuredError
from lagrange_os.common.ids import new_global_id
from lagrange_os.common.payloads import runtime_error
from lagrange_os.common.serialization import Unset, to_json_dict
from lagrange_os.common.time import parse_iso
from lagrange_os.harness.loop.interfaces import AgentLoopProposal
from lagrange_os.harness.loop.payloads import DeviceActionPayload, FinishPayload, WaitPayload
from lagrange_os.harness.loop.plan import RunPlan
from lagrange_os.harness.loop.proposal import ProposalReason, ProposalRecord, ProposalStatus
from lagrange_os.harness.loop.wake import WakeReservation
from lagrange_os.harness.session.decision_groups import DecisionGroup, decision_action_id
from lagrange_os.harness.session.facts import (
    PutGroup,
    PutProposal,
    RunChange,
    RunChanges,
    SetPlan,
    SetPlanning,
    SetWake,
)
from lagrange_os.harness.session.run import TERMINAL_RUN_STATUSES
from lagrange_os.harness.session.state_port import RunControlSnapshot


@dataclass(frozen=True)
class ProposalAdmissionFacts:
    """Bounded admission reads fenced by the control snapshot's state revision."""

    control: RunControlSnapshot
    previous: ProposalRecord | None
    active_plan: RunPlan | None
    short_query: bool = False


def admit_proposal(
    facts: ProposalAdmissionFacts,
    *,
    proposal: AgentLoopProposal,
    record: ProposalRecord,
    occurred_at: str,
    control_valid: bool,
    read_only: bool,
    proposal_error: StructuredError | None = None,
    control_identity: tuple[str, int] | None = None,
) -> RunChanges:
    """Derive atomic admission intents; the caller must fence these reads by revision."""
    control = facts.control
    if facts.previous is not None and facts.previous.status != "planning":
        return RunChanges((), occurred_at)
    record = replace(record, candidate_output=to_json_dict(proposal))
    if control.status in TERMINAL_RUN_STATUSES:
        return RunChanges(
            (PutProposal(replace(record, status="discarded", reason_code="control_invalidated")),),
            occurred_at,
        )
    consumed = SetPlanning(
        consumed_revision=max(control.planning_consumed_revision, record.input_revision)
    )
    rejection = _proposal_rejection(
        control,
        proposal,
        record,
        control_valid=control_valid,
        read_only=read_only,
        proposal_error=proposal_error,
        short_query=facts.short_query,
    )
    if rejection is not None:
        return RunChanges((consumed, PutProposal(rejection)), occurred_at)
    changed = control.planning_input_revision != record.input_revision
    status: ProposalStatus = "waited" if proposal.decisions[0].kind == "wait" else "accepted"
    changes = _admission_changes(
        proposal,
        record,
        facts.active_plan,
        occurred_at,
        status=status,
        reason_code="read_only_exception" if changed and status == "accepted" else None,
        control_identity=control_identity,
    )
    return RunChanges((consumed, *changes), occurred_at)


def _proposal_rejection(
    control: RunControlSnapshot,
    proposal: AgentLoopProposal,
    record: ProposalRecord,
    *,
    control_valid: bool,
    read_only: bool,
    proposal_error: StructuredError | None,
    short_query: bool,
) -> ProposalRecord | None:
    if not control_valid:
        return replace(record, status="discarded", reason_code="control_invalidated")
    changed = control.planning_input_revision != record.input_revision
    query_exception = (
        read_only
        and isinstance(proposal.plan, Unset)
        and control.planning_non_result_revision <= record.input_revision
    )
    if changed and not query_exception:
        return replace(record, status="discarded", reason_code="input_changed")
    if proposal.applied_input_ids:
        inbox = (record.actual_input or {}).get("inbox", ())
        visible = (
            {item.get("message_id") for item in inbox if isinstance(item, Mapping)}
            if isinstance(inbox, (list, tuple))
            else set()
        )
        if not visible.issuperset(proposal.applied_input_ids):
            proposal_error = runtime_error(
                "runtime.input_out_of_scope", "Applied message is outside this planning input."
            )
    if proposal_error is None and (
        proposal.wake_after_s is not None
        and proposal.wake_after_s > control.controls.max_wake_after_s
    ):
        proposal_error = runtime_error(
            "runtime.wake.limit_exceeded", "Reservation exceeds the trusted wake limit."
        )
    if proposal_error is not None:
        return replace(
            record, status="rejected", reason_code="invalid_proposal", error=proposal_error
        )
    if proposal.decisions[0].kind != "wait":
        return _execution_rejection(control, proposal, record, short_query=short_query)
    outstanding = control.pending_operation_count or control.inflight_operation_count
    parent_source = control.parent_run_id is not None and any(
        need.source == "parent"
        for need in proposal.decisions[0].require_payload(WaitPayload).waiting_for
    )
    if not outstanding and not parent_source and not changed and proposal.wake_after_s is None:
        return replace(
            record,
            status="failed",
            reason_code="no_progress",
            error=runtime_error(
                "runtime.no_progress", "wait requires an existing source of effective input."
            ),
        )
    return None


def _admission_changes(
    proposal: AgentLoopProposal,
    record: ProposalRecord,
    active_plan: RunPlan | None,
    occurred_at: str,
    *,
    status: ProposalStatus,
    reason_code: ProposalReason | None,
    control_identity: tuple[str, int] | None,
) -> tuple[RunChange, ...]:
    """Fix identities and display changes as one finite admission batch."""
    changes: list[RunChange] = []
    if not isinstance(proposal.plan, Unset):
        changes.append(SetPlan(proposal.plan))
    group_id = (
        new_global_id("dg")
        if status == "accepted" and proposal.decisions[0].kind != "signal"
        else None
    )
    action_ids = tuple(
        decision_action_id(group_id, index) if group_id is not None else new_global_id("action")
        for index, _ in enumerate(proposal.decisions)
    )
    reservation = None
    if proposal.decisions[0].kind == "finish":
        changes.append(SetWake(None))
    if proposal.wake_after_s is not None:
        reservation = WakeReservation(
            new_global_id("wake"),
            record.iteration_id,
            (
                parse_iso(occurred_at, "occurred_at") + timedelta(seconds=proposal.wake_after_s)
            ).isoformat(),
        )
        changes.append(SetWake(reservation))
    changes.append(
        PutProposal(
            replace(
                record,
                status=status,
                reason_code=reason_code,
                plan_committed=not isinstance(proposal.plan, Unset)
                and proposal.plan != active_plan,
                accepted_plan_update=(
                    {"plan": to_json_dict(proposal.plan) if proposal.plan is not None else None}
                    if not isinstance(proposal.plan, Unset)
                    else None
                ),
                group_id=group_id,
                action_ids=action_ids,
                decisions=proposal.decisions,
                accepted_at=occurred_at,
                wake_after_s=proposal.wake_after_s,
                wake_token=reservation.token if reservation is not None else None,
                wake_due_at=reservation.due_at if reservation is not None else None,
            )
        )
    )
    if group_id is not None:
        changes.append(
            PutGroup(
                DecisionGroup(
                    group_id=group_id,
                    decisions=proposal.decisions,
                    created_at=occurred_at,
                    iteration_id=record.iteration_id,
                    action_device_ids=tuple(
                        decision.require_payload(DeviceActionPayload).device_id
                        if decision.kind == "device_action"
                        else None
                        for decision in proposal.decisions
                    ),
                    root_run_id=control_identity[0] if control_identity else None,
                    control_generation=control_identity[1] if control_identity else None,
                )
            )
        )
    return tuple(changes)


def _execution_rejection(
    control: RunControlSnapshot,
    proposal: AgentLoopProposal,
    record: ProposalRecord,
    *,
    short_query: bool,
) -> ProposalRecord | None:
    """Check maintained capacity and outstanding obligations before Plan commit."""
    if (
        proposal.decisions[0].kind in {"query_operation", "cancel_operation"}
        and control.control_calls >= control.controls.max_control_calls
    ):
        return replace(
            record,
            status="rejected",
            reason_code="invalid_proposal",
            error=runtime_error(
                "operation.control.budget_exhausted", "Active control budget exhausted."
            ),
        )
    required = sum(
        decision.kind not in {"finish", "signal", "query_operation", "cancel_operation"}
        for decision in proposal.decisions
    )
    if required and control.inflight_operation_count + required > control.controls.operation_limit(
        short_query=short_query
    ):
        return replace(
            record,
            status="rejected",
            reason_code="capacity_exceeded",
            error=runtime_error(
                "runtime.inflight_capacity_exceeded", "Proposal exceeds the Run execution capacity."
            ),
        )
    finish = next((item for item in proposal.decisions if item.kind == "finish"), None)
    if (
        finish is not None
        and finish.require_payload(FinishPayload).status == "succeeded"
        and control.inflight_operation_count
    ):
        return replace(
            record,
            status="rejected",
            reason_code="invalid_proposal",
            error=runtime_error(
                "agent.finish_pending",
                "Successful finish requires all execution responsibilities to settle.",
            ),
        )
    return None
