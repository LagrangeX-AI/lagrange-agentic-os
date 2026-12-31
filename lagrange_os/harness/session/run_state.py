"""Serializable Harness run state."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Mapping

from lagrange_os.common.errors import StructuredError
from lagrange_os.common.hashing import stable_json_hash
from lagrange_os.common.serialization import assert_json_safe, freeze_json_mapping, to_json_dict
from lagrange_os.common.time import normalize_iso
from lagrange_os.harness.anomalies.contracts import AnomalyReport
from lagrange_os.harness.evaluation.contracts import RunAssessment
from lagrange_os.harness.governance.guardrails import GuardrailEscalationRef
from lagrange_os.harness.loop.plan import RunPlan
from lagrange_os.harness.loop.proposal import ProposalRecord
from lagrange_os.harness.loop.signals import RunMailbox
from lagrange_os.harness.loop.wake import WakeReservation
from lagrange_os.harness.operations.contracts import (
    OperationRecord,
    OperationRef,
    OperationTransition,
    apply_operation_record,
    operation_outcome_is_successful,
)
from lagrange_os.harness.recovery.contracts import RecoveryContext, RecoveryHumanVerification
from lagrange_os.harness.session.decision_groups import (
    DecisionGroup,
    DecisionResult,
    DecisionResultStatus,
)
from lagrange_os.harness.session.run import ExecutionMode, RunStatus
from lagrange_os.harness.session.run_controls import RunControls
from lagrange_os.harness.session.waiting import RunWaitInterval


@dataclass(frozen=True)
class RunState:
    """Serializable fact view for planning, inspection and explicit export.

    The backend owns canonical records; this detached view does not grant
    execution permission. ``recovery_context`` is derived by the coordinator.
    ``pending_operations`` projects refs for callers routing work by identity.
    """

    run_id: str
    status: RunStatus
    iteration_index: int
    profile: str
    execution_mode: ExecutionMode
    parent_run_id: str | None = None
    trigger_action_id: str | None = None
    controls: RunControls = field(default_factory=RunControls)
    pending_operation_records: tuple[OperationRecord, ...] = ()
    terminal_operation_records: tuple[OperationRecord, ...] = ()
    decision_groups: tuple[DecisionGroup, ...] = ()
    guardrail_review_escalations: tuple[GuardrailEscalationRef, ...] = ()
    last_error: StructuredError | None = None
    extension_snapshot_id: str | None = None
    active_plan: RunPlan | None = None
    evaluation_input: Mapping[str, object] | None = None
    terminal_world: Mapping[str, object] | None = None
    latest_assessment: RunAssessment | None = None
    assessment_feedback_revision: int = 0
    recovery_anomalies: tuple[AnomalyReport, ...] = ()
    recovery_verifications: tuple[RecoveryHumanVerification, ...] = ()
    recovery_context: RecoveryContext | None = None
    soft_anomalies: tuple[AnomalyReport, ...] = ()
    execution_deadline_at: str | None = None
    wake_reservation: WakeReservation | None = None
    control_calls: int = 0
    planning_input_revision: int = 1
    planning_consumed_revision: int = 0
    planning_non_result_revision: int = 1
    proposal_records: tuple[ProposalRecord, ...] = ()
    metadata: Mapping[str, object] = field(default_factory=dict)

    mailbox: RunMailbox = field(default_factory=RunMailbox)
    loop_feedback_revision: int = 0
    confirmed_finish_iteration_id: str | None = None
    base_soft_deadline_at: str | None = None
    hard_delegate_deadline_at: str | None = None
    root_paused_offset_at_start: float = 0.0
    paused_budget_total_s: float = 0.0
    budget_version: int = 0
    # Projection sampled by Runtime alongside the captured planning facts.
    effective_execution_deadline_at: str | None = None
    waiting: RunWaitInterval | None = None

    def __post_init__(self) -> None:
        _validate_run_identity(self)
        _validate_planning_revisions(self)
        _validate_operation_records(self)
        _validate_decision_groups(self)
        _validate_recovery_owner(self)
        assert_json_safe(self.metadata)
        if self.execution_deadline_at is not None:
            object.__setattr__(
                self,
                "execution_deadline_at",
                normalize_iso(self.execution_deadline_at, "RunState.execution_deadline_at"),
            )
        if self.terminal_world is not None:
            object.__setattr__(self, "terminal_world", freeze_json_mapping(self.terminal_world))
        if self.evaluation_input is not None:
            object.__setattr__(self, "evaluation_input", freeze_json_mapping(self.evaluation_input))

    @property
    def pending_operations(self) -> tuple[OperationRef, ...]:
        """Project pending owner-routing references from canonical records."""

        return tuple(record.ref for record in self.pending_operation_records)

    @property
    def latest_decision_group(self) -> DecisionGroup | None:
        """Return the newest DecisionGroup without storing a second group slot."""

        return self.decision_groups[-1] if self.decision_groups else None

    def with_proposal_record(self, record: ProposalRecord) -> RunState:
        """Update one iteration in place, preserving its input and bound group identity."""
        previous = next(
            (item for item in self.proposal_records if item.iteration_id == record.iteration_id),
            None,
        )
        if previous is None:
            return replace(self, proposal_records=(*self.proposal_records, record))
        if (previous.input_revision, previous.control_generation) != (
            record.input_revision,
            record.control_generation,
        ):
            raise ValueError("RunState cannot replace a proposal's input identity.")
        if previous.call_was_skipped and not record.call_was_skipped:
            raise ValueError("Confirmed uncalled input cannot become an actual call.")
        if (previous.created_at, previous.source_sequence) != (
            record.created_at,
            record.source_sequence,
        ):
            raise ValueError("RunState cannot replace a proposal source identity.")
        if (
            previous.status in {"waited", "discarded", "rejected", "failed"}
            and record.status != previous.status
        ):
            raise ValueError("Terminal proposal dispositions cannot change.")
        if previous.status == "accepted" and record.status not in {"accepted", "discarded"}:
            raise ValueError("Accepted proposal may only advance to discarded.")
        if (
            previous.candidate_output is not None
            and previous.candidate_output != record.candidate_output
        ):
            raise ValueError("Original candidate output cannot change.")
        if previous.actual_input != record.actual_input:
            raise ValueError("RunState cannot replace a proposal's actual input.")
        if previous.group_id is not None and previous.group_id != record.group_id:
            raise ValueError("RunState cannot replace a proposal's bound group identity.")
        if (
            previous.accepted_at is not None
            and previous.accepted_plan_update != record.accepted_plan_update
        ):
            raise ValueError("Accepted display update cannot change.")
        if previous.action_ids and (
            previous.action_ids,
            previous.decisions,
            previous.accepted_at,
        ) != (
            record.action_ids,
            record.decisions,
            record.accepted_at,
        ):
            raise ValueError("RunState cannot replace accepted Action identities or decisions.")
        return replace(
            self,
            proposal_records=tuple(
                record if item.iteration_id == record.iteration_id else item
                for item in self.proposal_records
            ),
        )

    def with_decision_group(self, group: DecisionGroup, *, occurred_at: str) -> RunState:
        """Append or update one uniquely identified DecisionGroup.

        A new group is appended in proposal order. Re-applying an existing group
        ID replaces only that group's lifecycle projection, which is needed when
        a paused guardrail review resumes the same proposal. A recorded proposal
        receives its group identity in this same transition, before policy I/O.
        """

        if not isinstance(group, DecisionGroup):
            raise TypeError("RunState.with_decision_group requires a DecisionGroup.")
        existing_index = next(
            (
                index
                for index, current in enumerate(self.decision_groups)
                if current.group_id == group.group_id
            ),
            None,
        )
        if existing_index is None:
            updated = replace(self, decision_groups=(*self.decision_groups, group))
        else:
            existing = self.decision_groups[existing_index]
            if existing.decisions != group.decisions:
                raise ValueError("RunState cannot replace decisions for an existing DecisionGroup.")
            if existing.created_at != group.created_at:
                raise ValueError("RunState cannot replace DecisionGroup creation identity.")
            if (existing.iteration_id, existing.root_run_id, existing.control_generation) != (
                group.iteration_id,
                group.root_run_id,
                group.control_generation,
            ):
                raise ValueError(
                    "RunState cannot replace DecisionGroup execution control identity."
                )
            if not _can_advance_action_device_ids(existing, group):
                raise ValueError("RunState cannot replace a bound Action entity identity.")
            if existing.effective_decisions != group.effective_decisions:
                raise ValueError("Effective decisions can change only through reviewed admission.")
            group = replace(
                group,
                governance_approved=existing.governance_approved or group.governance_approved,
                dispatch_started=tuple(
                    sorted(set(existing.dispatch_started) | set(group.dispatch_started))
                ),
                dispatch_closed=existing.dispatch_closed or group.dispatch_closed,
                evaluation=existing.evaluation
                if existing.evaluation_sequence > group.evaluation_sequence
                else group.evaluation,
                evaluation_sequence=max(existing.evaluation_sequence, group.evaluation_sequence),
            )
            group = _merge_group_results(self, existing, group, occurred_at=occurred_at)
            groups = list(self.decision_groups)
            groups[existing_index] = group
            updated = replace(self, decision_groups=tuple(groups))
        proposal = next(
            (item for item in updated.proposal_records if item.iteration_id == group.iteration_id),
            None,
        )
        if proposal is not None:
            updated = updated.with_proposal_record(replace(proposal, group_id=group.group_id))
        for record in (
            *updated.pending_operation_records,
            *updated.terminal_operation_records,
        ):
            updated = updated.project_operation(record, occurred_at=occurred_at)
        return updated

    def with_reviewed_decision_group(self, group: DecisionGroup, *, occurred_at: str) -> RunState:
        """Commit review parameters only while the latest group's approval is associated.

        Proposal identity remains immutable. Existing business results or registered
        executions prevent a second review from changing already dispatched parameters.
        """

        if not isinstance(group, DecisionGroup):
            raise TypeError("Reviewed admission requires a DecisionGroup.")
        existing = next(
            (item for item in self.decision_groups if item.group_id == group.group_id), None
        )
        if existing is None or existing.effective_decisions == group.effective_decisions:
            return self.with_decision_group(group, occurred_at=occurred_at)
        if existing.governance_approved:
            raise ValueError("Approved governance cannot replace effective decisions.")
        if existing.decisions != group.decisions or existing.created_at != group.created_at:
            raise ValueError("Reviewed decisions cannot replace the original proposal identity.")
        if existing != self.latest_decision_group or not _can_review_parameters(
            self, existing, group
        ):
            raise ValueError(
                "Effective decisions require an associated, undispatched approval group."
            )
        # The ordinary writer still validates identity and projects canonical results;
        # only this checked path permits replacing the effective parameter tuple.
        prepared = replace(
            self,
            decision_groups=(
                *self.decision_groups[:-1],
                replace(existing, effective_decisions=group.effective_decisions),
            ),
        )
        return prepared.with_decision_group(group, occurred_at=occurred_at)

    def record_pending_operations(
        self,
        records: tuple[OperationRecord, ...],
        *,
        occurred_at: str,
    ) -> RunState:
        """Merge pending Operation facts without removing older groups or facts."""

        pending_by_id = {
            record.ref.operation_id: record for record in self.pending_operation_records
        }
        terminal_by_id = {
            record.ref.operation_id: record for record in self.terminal_operation_records
        }
        accepted_records: list[OperationRecord] = []
        for record in records:
            if record.ref.run_id != self.run_id:
                raise ValueError("Pending Operation must belong to the current Run.")
            if record.ref.status != "pending":
                raise ValueError("record_pending_operations requires pending records.")
            operation_id = record.ref.operation_id
            existing_terminal = terminal_by_id.get(operation_id)
            if existing_terminal is not None:
                if not same_operation_identity(existing_terminal.ref, record.ref):
                    raise ValueError(
                        "Pending Operation immutable identity conflicts with terminal fact."
                    )
                continue
            existing = pending_by_id.get(operation_id)
            if existing is not None and not same_operation_identity(existing.ref, record.ref):
                raise ValueError("Pending Operation immutable identity conflicts.")
            pending_by_id[operation_id] = record
            accepted_records.append(record)
        updated = replace(self, pending_operation_records=tuple(pending_by_id.values()))
        for record in accepted_records:
            updated = updated.project_operation(record, occurred_at=occurred_at)
        return updated

    def apply_operation_transition(
        self,
        current: OperationRecord,
        transition: OperationTransition,
        *,
        occurred_at: str,
    ) -> RunState:
        """Apply an already arbitrated result against its exact original record.

        Runtime validates input authority before arbitration. This storage step
        checks identity and the expected fact, without treating local evidence
        as a new provider message or reopening completed DecisionGroups.
        """
        records = (*self.pending_operation_records, *self.terminal_operation_records)
        existing = next(
            (item for item in records if item.ref.operation_id == current.ref.operation_id), None
        )
        record = transition.record
        if (
            existing is None
            or stable_json_hash(to_json_dict(existing)) != stable_json_hash(to_json_dict(current))
            or current.ref.run_id != self.run_id
        ):
            raise ValueError("Operation transition does not match current canonical record.")
        if not same_operation_identity(current.ref, record.ref):
            raise ValueError("Operation transition immutable identity conflicts.")
        if transition.status != "applied":
            return self
        pending = {item.ref.operation_id: item for item in self.pending_operation_records}
        terminal = {item.ref.operation_id: item for item in self.terminal_operation_records}
        if record.ref.status == "pending":
            terminal.pop(record.ref.operation_id, None)
            pending[record.ref.operation_id] = record
        else:
            pending.pop(record.ref.operation_id, None)
            terminal[record.ref.operation_id] = record
        return replace(
            self,
            pending_operation_records=tuple(pending.values()),
            terminal_operation_records=tuple(terminal.values()),
        ).project_operation(record, occurred_at=occurred_at)

    def record_terminal_operation(self, record: OperationRecord, *, occurred_at: str) -> RunState:
        """Store a terminal Operation; refinements do not reopen its DecisionGroup."""

        record = _validated_terminal_record(self, record)
        existing_index = next(
            (
                index
                for index, item in enumerate(self.terminal_operation_records)
                if item.ref.operation_id == record.ref.operation_id
            ),
            None,
        )
        if existing_index is not None:
            existing = self.terminal_operation_records[existing_index]
            if not same_operation_identity(existing.ref, record.ref):
                raise ValueError("Terminal Operation immutable identity conflicts.")
            transition = apply_operation_record(existing, record)
            if transition.status in {"duplicate", "stale"}:
                return self.project_operation(existing, occurred_at=occurred_at)
            if transition.status == "conflict":
                raise ValueError("Terminal Operation conflicts with canonical fact.")
            record = transition.record
            records = list(self.terminal_operation_records)
            records[existing_index] = record
            return replace(
                self,
                pending_operation_records=_without_operation(
                    self.pending_operation_records,
                    operation_id=record.ref.operation_id,
                ),
                terminal_operation_records=tuple(records),
            ).project_operation(record, occurred_at=occurred_at)
        return replace(
            self,
            pending_operation_records=_without_operation(
                self.pending_operation_records,
                operation_id=record.ref.operation_id,
            ),
            terminal_operation_records=self.terminal_operation_records + (record,),
        ).project_operation(record, occurred_at=occurred_at)

    def with_plan(
        self,
        *,
        plan: RunPlan | None,
    ) -> RunState:
        """Validate and commit one Agent-authored Plan value without I/O."""

        if plan is not None and not isinstance(plan, RunPlan):
            raise TypeError("RunState.with_plan requires RunPlan or None.")
        return self if plan == self.active_plan else replace(self, active_plan=plan)

    def project_operation(self, record: OperationRecord, *, occurred_at: str) -> RunState:
        """Project one Operation update into its owning DecisionGroup."""

        return _project_operation_into_decision_group(self, record, occurred_at=occurred_at)

    def retire_unissued_decisions(
        self, group_id: str, error: StructuredError, *, occurred_at: str
    ) -> RunState:
        """Settle unissued decisions without replacing actual execution facts."""
        group = next(item for item in self.decision_groups if item.group_id == group_id)
        issued = {
            record.ref.decision_index
            for record in (*self.pending_operation_records, *self.terminal_operation_records)
            if record.ref.decision_group_id == group_id
            and not is_guardrail_approval_operation(record.ref)
        }
        issued.update(group.dispatch_started)
        group = replace(group, dispatch_closed=True)
        settled = {result.decision_index for result in group.results}
        for index, decision in enumerate(group.decisions):
            if index not in issued and index not in settled:
                group = group.with_result(
                    DecisionResult(
                        decision_index=index,
                        kind=decision.kind,
                        status="failed",
                        error=error,
                        not_dispatched=decision.kind in {"device_action", "tool_call", "delegate"},
                    ),
                    occurred_at=occurred_at,
                )
        return self.with_decision_group(group, occurred_at=occurred_at)


def compose_decision_result(
    current: DecisionResult,
    record: OperationRecord,
) -> DecisionResult:
    """Project original Operation evidence into its Action's current result."""

    if record.settlement_basis == "local_not_dispatched" and current.kind != "delegate":
        return replace(
            current,
            status="failed",
            operation=None,
            not_dispatched=current.kind in {"device_action", "tool_call"},
            result={},
            progress={},
            error=None,
        )
    if current.error is not None and current.error.code in {
        "execution.output_limit",
        "execution.output_invalid",
    }:
        return replace(
            current, status="failed", operation=record.ref, progress=dict(record.progress)
        )
    if (
        record.settlement_basis == "local_uncertainty"
        and current.status == "failed"
        and current.error is not None
    ):
        # The actual call can fail its return contract while its execution is
        # still unproven. Keep that Action error without inventing provider failure.
        return replace(current, operation=record.ref, progress=dict(record.progress))
    return _compose_standard_decision_result(current, record)


def _merge_group_results(
    state: RunState,
    existing: DecisionGroup,
    incoming: DecisionGroup,
    *,
    occurred_at: str,
) -> DecisionGroup:
    """Merge a dispatch summary into canonical returns without restamping original facts."""
    records = {
        record.ref.operation_id: record
        for record in (
            *state.pending_operation_records,
            *state.terminal_operation_records,
        )
    }
    original_results = {result.decision_index: result for result in existing.results}
    merged = replace(incoming, results=existing.results).with_derived_status()
    for result in incoming.results:
        original = original_results.get(result.decision_index)
        if original is not None and original.not_dispatched:
            # This is a confirmed retirement, whereas a dispatch summary only
            # describes what its caller observed after permission was revoked.
            continue
        if (
            result.operation is not None
            and (record := records.get(result.operation.operation_id)) is not None
        ):
            result = compose_decision_result(result, record)
        merged = merged.with_result(result, occurred_at=occurred_at)
    return merged


def _validate_run_identity(state: RunState) -> None:
    if not state.run_id.strip():
        raise ValueError("RunState.run_id must be non-empty.")
    if state.iteration_index < 0:
        raise ValueError("RunState.iteration_index must be non-negative.")
    if not state.profile.strip():
        raise ValueError("RunState.profile must be non-empty.")
    if (state.parent_run_id is None) != (state.trigger_action_id is None):
        raise ValueError("RunState.parent_run_id and trigger_action_id must be provided together.")
    if state.parent_run_id is not None and not state.parent_run_id.strip():
        raise ValueError("RunState.parent_run_id must be non-empty when provided.")
    if state.trigger_action_id is not None and not state.trigger_action_id.strip():
        raise ValueError("RunState.trigger_action_id must be non-empty when provided.")


def _validate_planning_revisions(state: RunState) -> None:
    if not 0 <= state.planning_consumed_revision <= state.planning_input_revision:
        raise ValueError("RunState planning consumed revision exceeds input revision.")
    if not 0 <= state.planning_non_result_revision <= state.planning_input_revision:
        raise ValueError("RunState planning non-result revision exceeds input revision.")
    proposal_ids = tuple(record.iteration_id for record in state.proposal_records)
    if len(set(proposal_ids)) != len(proposal_ids):
        raise ValueError("RunState proposal iteration IDs must be unique.")


def _validate_operation_records(state: RunState) -> None:
    pending = state.pending_operation_records
    terminal = state.terminal_operation_records
    if any(record.ref.status != "pending" for record in pending):
        raise ValueError("RunState.pending_operation_records must contain pending records.")
    if any(record.ref.status == "pending" for record in terminal):
        raise ValueError("RunState.terminal_operation_records must contain terminal records.")
    pending_ids = tuple(record.ref.operation_id for record in pending)
    terminal_ids = tuple(record.ref.operation_id for record in terminal)
    if len(set(pending_ids)) != len(pending_ids):
        raise ValueError("RunState pending Operation IDs must be unique.")
    if len(set(terminal_ids)) != len(terminal_ids):
        raise ValueError("RunState terminal Operation IDs must be unique.")
    if set(pending_ids) & set(terminal_ids):
        raise ValueError("RunState pending and terminal Operation IDs must be disjoint.")
    if any(record.ref.run_id != state.run_id for record in (*pending, *terminal)):
        raise ValueError("RunState Operation facts must belong to the current Run.")


def _validate_decision_groups(state: RunState) -> None:
    if any(not isinstance(group, DecisionGroup) for group in state.decision_groups):
        raise TypeError("RunState.decision_groups must contain DecisionGroup values.")
    group_ids = tuple(group.group_id for group in state.decision_groups)
    if len(set(group_ids)) != len(group_ids):
        raise ValueError("RunState decision group IDs must be unique.")


def _validate_recovery_owner(state: RunState) -> None:
    if state.recovery_verifications and state.parent_run_id is not None:
        raise ValueError("Stop verification associations belong to the root Run.")
    for values, name in (
        ((item.anomaly_id for item in state.recovery_anomalies), "anomaly"),
        ((item.request_id for item in state.recovery_verifications), "verification request"),
        ((item.operation_id for item in state.recovery_verifications), "verification Operation"),
    ):
        identities = tuple(values)
        if len(set(identities)) != len(identities):
            raise ValueError(f"Recovery {name} identities must be unique.")


def _project_operation_into_decision_group(
    state: RunState,
    record: OperationRecord,
    *,
    occurred_at: str,
) -> RunState:
    if not _operation_targets_current_group(state, record.ref):
        return state
    if is_guardrail_approval_operation(record.ref):
        return state
    group = next(
        (
            group
            for group in state.decision_groups
            if group.group_id == record.ref.decision_group_id
        ),
        None,
    )
    assert group is not None
    decision_index = record.ref.decision_index
    assert decision_index is not None
    current = next(
        (result for result in group.results if result.decision_index == decision_index),
        None,
    )
    if current is None:
        return state
    if not same_operation_identity(current.operation, record.ref):
        return state
    result = compose_decision_result(current, record)
    projected = group.with_result(result, occurred_at=occurred_at)
    if projected is group:
        return state
    groups = list(state.decision_groups)
    group_index = next(
        index for index, current in enumerate(groups) if current.group_id == group.group_id
    )
    groups[group_index] = projected
    return replace(state, decision_groups=tuple(groups))


def _compose_standard_decision_result(
    current: DecisionResult,
    record: OperationRecord,
) -> DecisionResult:
    status = _decision_result_status(record.ref.status)
    if (
        record.ref.kind == "device"
        and record.ref.status == "succeeded"
        and not operation_outcome_is_successful(record)
    ):
        status = "uncertain"
    return replace(
        current,
        status=status,
        operation=record.ref,
        result=dict(record.result),
        progress=dict(record.progress),
        error=_operation_error(record),
    )


def is_guardrail_approval_operation(operation: OperationRef) -> bool:
    """Return whether an Operation settles governance rather than a Decision."""

    return operation.kind == "approval"


def _operation_targets_current_group(state: RunState, operation: OperationRef) -> bool:
    group = next(
        (group for group in state.decision_groups if group.group_id == operation.decision_group_id),
        None,
    )
    index = operation.decision_index
    return (
        group is not None
        and operation.run_id == state.run_id
        and operation.decision_group_id == group.group_id
        and index is not None
        and index < len(group.decisions)
    )


def same_operation_identity(operation: object | None, candidate: OperationRef) -> bool:
    """Match the original Operation independently of later status and timestamps."""
    return (
        isinstance(operation, OperationRef)
        and operation.operation_id == candidate.operation_id
        and operation.run_id == candidate.run_id
        and operation.kind == candidate.kind
        and operation.operation_name == candidate.operation_name
        and operation.target_id == candidate.target_id
        and operation.target_description == candidate.target_description
        and operation.idempotency_key == candidate.idempotency_key
        and operation.device_id == candidate.device_id
        and operation.dispatch_epoch == candidate.dispatch_epoch
        and operation.decision_group_id == candidate.decision_group_id
        and operation.decision_index == candidate.decision_index
    )


def _can_advance_action_device_ids(current: DecisionGroup, candidate: DecisionGroup) -> bool:
    """Allow missing entity identities to bind once without changing prior bindings."""

    if current.action_device_ids is None:
        return True
    if candidate.action_device_ids is None:
        return False
    return all(
        current_id is None or current_id == candidate_id
        for current_id, candidate_id in zip(
            current.action_device_ids,
            candidate.action_device_ids,
        )
    )


def _without_operation(
    records: tuple[OperationRecord, ...],
    *,
    operation_id: str,
) -> tuple[OperationRecord, ...]:
    return tuple(record for record in records if record.ref.operation_id != operation_id)


def _validated_terminal_record(state: RunState, record: OperationRecord) -> OperationRecord:
    if record.ref.run_id != state.run_id:
        raise ValueError("Terminal Operation must belong to the current Run.")
    if record.ref.status == "pending":
        raise ValueError("record_terminal_operation requires a terminal record.")
    pending = next(
        (
            item
            for item in state.pending_operation_records
            if item.ref.operation_id == record.ref.operation_id
        ),
        None,
    )
    if pending is not None and not same_operation_identity(pending.ref, record.ref):
        raise ValueError("Terminal Operation immutable identity conflicts with pending fact.")
    candidate = (
        replace(record, outcome="unknown")
        if record.ref.kind != "tool" and record.outcome is None
        else record
    )
    return apply_operation_record(pending, candidate).record if pending is not None else candidate


def _decision_result_status(status: str) -> DecisionResultStatus:
    if status == "pending":
        return "pending"
    if status == "succeeded":
        return "succeeded"
    if status in {"failed", "cancelled"}:
        return "failed"
    return "uncertain"


def _operation_error(record: OperationRecord) -> StructuredError | None:
    if record.error is not None:
        return record.error
    messages = {
        "failed": ("operation.failed", "Operation failed"),
        "cancelled": ("operation.cancelled", "Operation was cancelled"),
        "unknown": ("operation.unknown", "Operation result is unknown"),
    }
    error = messages.get(record.ref.status)
    if error is None:
        return None
    code, message = error
    return StructuredError(
        code=code,
        message=f"{message}: {record.ref.operation_id}",
    )


def _can_review_parameters(
    state: RunState, current: DecisionGroup, candidate: DecisionGroup
) -> bool:
    records = (*state.pending_operation_records, *state.terminal_operation_records)
    if (
        current.root_run_id is not None
        and current.control_generation is not None
        and not current.results
        and not candidate.results
        and not any(record.ref.decision_group_id == current.group_id for record in records)
    ):
        # The admitted proposal is persisted before policy I/O so even approval
        # submission can verify its original control generation. Its initial
        # review may still constrain parameters before any execution is issued.
        return current.effective_decisions == current.decisions
    approvals = {
        record.ref.operation_id
        for record in records
        for escalation in state.guardrail_review_escalations
        if record.ref.operation_id == escalation.operation_id
        and escalation.escalation_kind == "approval"
        and record.ref.run_id == state.run_id
        and is_guardrail_approval_operation(record.ref)
        and record.ref.decision_group_id == current.group_id
        and record.ref.decision_index == escalation.decision_index
        and 0 <= escalation.decision_index < len(current.decisions)
        and record.ref.target_id == escalation.request_id
    }
    if not approvals:
        return False
    if any(
        record.ref.decision_group_id == current.group_id
        and record.ref.operation_id not in approvals
        for record in records
    ):
        return False
    return all(
        result.operation is not None
        and result.operation.operation_id in approvals
        and is_guardrail_approval_operation(result.operation)
        and result.operation.run_id == state.run_id
        and result.operation.decision_group_id == current.group_id
        for result in (*current.results, *candidate.results)
    )
