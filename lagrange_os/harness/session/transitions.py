"""Pure, bounded Run fact transitions; persistence and process control remain outside."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from lagrange_os.common.errors import StructuredError
from lagrange_os.common.hashing import stable_json_hash
from lagrange_os.common.serialization import (
    Unset,
    deep_copy_contract_value,
    freeze_json_mapping,
    to_json_dict,
)
from lagrange_os.common.time import normalize_iso, parse_iso
from lagrange_os.harness.anomalies.contracts import AnomalyReport
from lagrange_os.harness.evaluation.contracts import RunAssessment
from lagrange_os.harness.loop.plan import RunPlan
from lagrange_os.harness.loop.proposal import ProposalReason, ProposalRecord
from lagrange_os.harness.loop.signals import RunMailbox
from lagrange_os.harness.loop.wake import WakeReservation
from lagrange_os.harness.operations.contracts import (
    OperationRecord,
    OperationRef,
    OperationTransition,
    apply_app_device_effect_inference,
    apply_device_effect_verification,
    apply_device_query_read,
    apply_device_stop_evidence,
    apply_operation_local_uncertainty,
    apply_operation_record,
    apply_operation_update,
    apply_retained_operation_stop,
)
from lagrange_os.harness.recovery.lifecycle import arbitrate_anomaly
from lagrange_os.harness.session import facts as f
from lagrange_os.harness.session._transitions import mutation_result
from lagrange_os.harness.session.decision_groups import (
    DecisionGroup,
    DecisionResult,
    advance_operation_evidence,
)
from lagrange_os.harness.session.execution_budget import earliest_deadline
from lagrange_os.harness.session.facts import require_identity
from lagrange_os.harness.session.planning import decision_planning_facts, operation_planning_fact
from lagrange_os.harness.session.run import TERMINAL_RUN_STATUSES, RunResult, RunStatus
from lagrange_os.harness.session.run_state import (
    RunState,
    compose_decision_result,
    is_guardrail_approval_operation,
    same_operation_identity,
)
from lagrange_os.harness.session.state_port import RunMutationResult
from lagrange_os.harness.session.wait_transitions import RunWaitReduction


class RunFactConflict(ValueError):
    """A domain conflict; the coordinator must not publish any part of this change."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(message)


class _Transition:
    """Ephemeral pure calculation over one detached read set, never a mutable fact owner."""

    def __init__(
        self, facts: f.RunFactSlice, occurred_at: str, admission_mailbox: RunMailbox
    ) -> None:
        self._facts = facts
        self._occurred_at = occurred_at
        self._header = facts.header
        self._result = facts.result
        self._header_fields: set[str] = set()
        self._operations: dict[str, OperationRecord] = {}
        self._groups: dict[str, DecisionGroup] = {}
        self._proposals: dict[str, ProposalRecord] = {}
        self._read_ids: set[str] = set()
        self._waiting = RunWaitReduction(facts.header.waiting, occurred_at)
        self._admission_mailbox = admission_mailbox

    def _operation(self, operation_id: str) -> OperationRecord | None:
        return self._operations.get(operation_id) or self._facts.operations[operation_id]

    def _group(self, group_id: str) -> DecisionGroup | None:
        return self._groups.get(group_id) or self._facts.groups[group_id]

    def _original_proposal(self, iteration_id: str) -> ProposalRecord | None:
        return self._facts.proposals[iteration_id]

    def _group_operation_ids(self, group_id: str) -> tuple[str, ...]:
        if self._facts.groups[group_id] is None:
            return ()
        return self._facts.group_operation_ids[group_id]

    def _latest_group(self) -> DecisionGroup | None:
        new = [group for key, group in self._groups.items() if self._facts.groups[key] is None]
        if new:
            return new[-1]
        key = self._facts.latest_group_id
        return self._group(key) if key is not None else None

    def _stage_header(self, **values: Any) -> None:
        self._header = replace(self._header, **values)
        self._header_fields.update(values)

    def _local(
        self,
        *,
        operation: OperationRecord | None = None,
        group: DecisionGroup | None = None,
        related: bool = False,
    ) -> RunState:
        records: dict[str, OperationRecord] = {}
        if operation is not None:
            records[operation.ref.operation_id] = operation
        if group is not None and related:
            for operation_id in self._group_operation_ids(group.group_id):
                current = self._operation(operation_id)
                if current is not None:
                    records[operation_id] = current
            for current in self._operations.values():
                if current.ref.decision_group_id == group.group_id:
                    records[current.ref.operation_id] = current
        return replace(
            self._header.local_state(),
            pending_operation_records=tuple(
                record for record in records.values() if record.ref.status == "pending"
            ),
            terminal_operation_records=tuple(
                record for record in records.values() if record.ref.status != "pending"
            ),
            decision_groups=(group,) if group else (),
        )

    def merge_operation(
        self,
        record: OperationRecord,
        *,
        reject_conflict: bool = False,
        only_if_absent: bool = False,
    ) -> None:
        """Reuse canonical arbitration without allowing a terminal identity to reopen."""
        _validate_operation_identity(record.ref)
        if record.ref.run_id != self._header.run_id:
            raise ValueError("Operation must belong to the current Run.")
        self._read_ids.add(record.ref.operation_id)
        current = self._operation(record.ref.operation_id)
        if current is None and (
            record.verified_effect is not None
            or record.app_effect_inference is not None
            or record.device_query_read_digest is not None
        ):
            raise RunFactConflict(
                "runtime.operation.update_conflict", "Provider cannot introduce human effect proof."
            )
        if only_if_absent:
            if record.ref.status != "pending":
                raise ValueError("Only pending registration may skip an existing Operation.")
            if current is not None:
                return
        if record.ref.submitted_at is None:
            submitted_at = current.ref.submitted_at if current is not None else self._occurred_at
            record = replace(record, ref=replace(record.ref, submitted_at=submitted_at))
        if current is None and record.ref.updated_at is None:
            record = replace(record, ref=replace(record.ref, updated_at=record.ref.submitted_at))
        if current is not None:
            transition = apply_operation_record(current, record)
            if transition.status == "conflict" and reject_conflict:
                raise RunFactConflict(
                    "runtime.operation.update_conflict", "Conflicting Operation fact."
                )
            self.apply_operation_transition(current, transition)
            return
        group = self._group(record.ref.decision_group_id) if record.ref.decision_group_id else None
        local = self._local(operation=current, group=group)
        updated = (
            local.record_pending_operations((record,), occurred_at=self._occurred_at)
            if record.ref.status == "pending"
            else local.record_terminal_operation(record, occurred_at=self._occurred_at)
        )
        accepted = next(
            iter((*updated.pending_operation_records, *updated.terminal_operation_records))
        )
        self._waiting.operation(None, accepted)
        self._operations[accepted.ref.operation_id] = accepted
        if updated.decision_groups:
            self._groups[updated.decision_groups[0].group_id] = updated.decision_groups[0]

    def apply_operation_transition(
        self, current: OperationRecord, transition: OperationTransition
    ) -> None:
        """Apply an authorized transition using only its canonical record and group."""
        _validate_operation_identity(current.ref)
        self._read_ids.add(current.ref.operation_id)
        existing = self._operation(current.ref.operation_id)
        if (
            transition.status == "applied"
            and transition.record.ref.updated_at is None
            and transition.record.verified_effect is None
            and transition.record.app_effect_inference is None
        ):
            transition = replace(
                transition,
                record=replace(
                    transition.record,
                    ref=replace(transition.record.ref, updated_at=self._occurred_at),
                ),
            )
        group = (
            self._group(current.ref.decision_group_id) if current.ref.decision_group_id else None
        )
        updated = self._local(operation=existing, group=group).apply_operation_transition(
            current, transition, occurred_at=self._occurred_at
        )
        if transition.status != "applied":
            return
        self._waiting.operation(current, transition.record)
        self._operations[current.ref.operation_id] = transition.record
        if updated.decision_groups:
            self._groups[updated.decision_groups[0].group_id] = advance_operation_evidence(
                group, updated.decision_groups[0], current.ref, occurred_at=self._occurred_at
            )

    def _mark_tool_invocation_exited(self, operation: OperationRef) -> None:
        current = self._operation(operation.operation_id)
        if (
            current is None
            or current.ref.kind != "tool"
            or current.settlement_basis == "local_not_dispatched"
            or replace(
                current.ref,
                status=operation.status,
                submitted_at=operation.submitted_at,
                updated_at=operation.updated_at,
            )
            != operation
        ):
            raise ValueError("Software exit requires the original dispatched Tool Operation.")
        if not current.software_invocation_exited:
            self.apply_operation_transition(
                current,
                OperationTransition("applied", replace(current, software_invocation_exited=True)),
            )

    def bind_operation(self, operation: OperationRef) -> None:
        """Bind once; same-identity terminal retries retain the authoritative record."""
        _validate_operation_identity(operation)
        self._read_ids.add(operation.operation_id)
        current = self._operation(operation.operation_id)
        if current is None:
            self.merge_operation(OperationRecord(ref=operation), reject_conflict=True)
            return
        operation = replace(
            operation,
            submitted_at=operation.submitted_at or current.ref.submitted_at,
            updated_at=operation.updated_at or current.ref.updated_at,
        )
        if current.ref.status != "pending":
            if (
                replace(current.ref, status=operation.status, updated_at=operation.updated_at)
                != operation
            ):
                raise RunFactConflict(
                    "runtime.operation.identity_conflict", "Operation identity changed."
                )
            return
        if current.ref.device_id not in (
            None,
            operation.device_id,
        ) or current.ref.dispatch_epoch not in (None, operation.dispatch_epoch):
            raise RunFactConflict("runtime.operation.identity_conflict", "Device binding changed.")
        if (
            replace(
                current.ref, device_id=operation.device_id, dispatch_epoch=operation.dispatch_epoch
            )
            != operation
        ):
            raise RunFactConflict(
                "runtime.operation.identity_conflict", "Operation identity changed."
            )
        updated = replace(current, ref=operation)
        self._operations[operation.operation_id] = updated
        group = self._group(operation.decision_group_id) if operation.decision_group_id else None
        projected = self._local(operation=updated, group=group).project_operation(
            updated, occurred_at=self._occurred_at
        )
        if projected.decision_groups:
            self._groups[projected.decision_groups[0].group_id] = projected.decision_groups[0]

    def register_operation(self, operation: OperationRef) -> None:
        """Preserve the exact original registration without merging later evidence."""
        _validate_operation_identity(operation)
        self._read_ids.add(operation.operation_id)
        current = self._operation(operation.operation_id)
        if current is None:
            self.merge_operation(OperationRecord(ref=operation), reject_conflict=True)
            return
        normalized = replace(
            operation,
            submitted_at=operation.submitted_at or current.ref.submitted_at,
            updated_at=operation.updated_at or current.ref.updated_at,
        )
        if current.ref != normalized:
            raise RunFactConflict(
                "runtime.operation.identity_conflict", "Operation registration changed."
            )

    def register_approval(self, change: f.RegisterApproval) -> None:
        """Append one approval only while its reviewed Action is still eligible."""
        operation, association, reviewed = change.operation, change.association, change.group
        index = association.decision_index
        if (
            operation.operation_id != association.operation_id
            or operation.decision_group_id != reviewed.group_id
            or operation.decision_index != index
            or index >= len(reviewed.effective_decisions)
            or association.reviewed_decision != reviewed.effective_decisions[index]
        ):
            raise RunFactConflict(
                "runtime.operation.identity_conflict", "Approval differs from its reviewed Action."
            )
        group = self._latest_group()
        if (
            self._header.status not in {"running", "waiting"}
            or group is None
            or group.group_id != reviewed.group_id
            or group.iteration_id != reviewed.iteration_id
            or group.root_run_id != reviewed.root_run_id
            or group.control_generation != reviewed.control_generation
            or group.decisions != reviewed.decisions
            or group.effective_decisions != reviewed.effective_decisions
            or group.dispatch_closed
            or group.governance_approved
            or index in group.dispatch_started
            or any(
                result.decision_index == index
                and (
                    result.operation is None
                    or not is_guardrail_approval_operation(result.operation)
                )
                for result in group.results
            )
            or self._approval_has_execution_evidence(change)
        ):
            raise RunFactConflict(
                "runtime.approval.admission_closed", "Original approval is no longer eligible."
            )
        self.register_operation(operation)
        self._stage_header(
            guardrail_review_escalations=(*self._header.guardrail_review_escalations, association)
        )

    def _approval_has_execution_evidence(self, change: f.RegisterApproval) -> bool:
        operation, association = change.operation, change.association
        current = self._operation(operation.operation_id)
        if current is not None and not same_operation_identity(current.ref, operation):
            raise RunFactConflict(
                "runtime.operation.identity_conflict", "Approval Operation identity changed."
            )
        for item in self._header.guardrail_review_escalations:
            if self._operation(item.operation_id) is None:
                raise RunFactConflict(
                    "runtime.operation.missing", "Approval lost its original Operation."
                )
            if (
                item.operation_id == operation.operation_id
                or item.request_id == association.request_id
            ):
                if replace(item, operation_id=operation.operation_id) != association:
                    raise RunFactConflict(
                        "runtime.operation.identity_conflict", "Approval association changed."
                    )
                return True
        if current is not None:
            return True
        for key in self._group_operation_ids(change.group.group_id):
            record = self._operation(key)
            if record is None:
                raise RunFactConflict(
                    "runtime.operation.missing", "DecisionGroup lost an indexed Operation."
                )
            ref = record.ref
            if is_guardrail_approval_operation(ref):
                if ref.target_id == association.request_id:
                    return True
                if ref.status not in {"pending", "unknown"}:
                    continue
            if ref.decision_index == association.decision_index:
                return True
        return False

    def put_group(self, group: DecisionGroup, *, reviewed: bool = False) -> None:
        """Apply existing group identity/approval rules to this group's related facts."""
        require_identity(group.group_id)
        current = self._group(group.group_id)
        if (
            reviewed
            and current is not None
            and current.effective_decisions != group.effective_decisions
            and current != self._latest_group()
        ):
            raise ValueError("Reviewed admission requires the latest DecisionGroup.")
        local = self._local(group=current, related=True)
        if current is None:
            local = self._local(group=group, related=True)
            local = replace(local, decision_groups=())
        updated = (
            local.with_reviewed_decision_group(group, occurred_at=self._occurred_at)
            if reviewed
            else local.with_decision_group(group, occurred_at=self._occurred_at)
        )
        self._groups[group.group_id] = updated.decision_groups[0]
        proposal = (
            (self._proposals.get(group.iteration_id) or self._original_proposal(group.iteration_id))
            if group.iteration_id
            else None
        )
        if proposal is not None:
            self.put_proposal(replace(proposal, group_id=group.group_id))

    def _retire_undispatched_operation(self, change: f.RetireUndispatchedOperation) -> None:
        from lagrange_os.harness.operations.contracts import apply_operation_not_dispatched

        current = self._operation(change.operation.operation_id)
        if current is None:
            raise RunFactConflict(
                "runtime.operation.missing",
                "Unclaimed intent must retain its original Operation.",
            )
        if (
            replace(
                current.ref,
                status=change.operation.status,
                submitted_at=change.operation.submitted_at,
                updated_at=change.operation.updated_at,
            )
            != change.operation
        ):
            raise RunFactConflict(
                "runtime.operation.identity_conflict", "Unclaimed intent identity changed."
            )
        # A late retirement cannot replace the approval's already recorded outcome.
        if (
            not change.retire_action
            and is_guardrail_approval_operation(current.ref)
            and current.ref.status != "pending"
        ):
            return
        transition = apply_operation_not_dispatched(
            current, occurred_at=self._occurred_at, error=change.error
        )
        if transition.status == "conflict":
            raise RunFactConflict(
                "runtime.operation.dispatched",
                "Accepted provider evidence cannot become not-dispatched.",
            )
        if change.retire_action and current.ref.decision_group_id is not None:
            group = self._group(current.ref.decision_group_id)
            if group is not None:
                self._groups[group.group_id] = replace(
                    group,
                    dispatch_closed=True,
                    dispatch_started=tuple(
                        index
                        for index in group.dispatch_started
                        if index != current.ref.decision_index
                    ),
                )
        self.apply_operation_transition(current, transition)
        if change.retire_action and current.ref.decision_group_id is not None:
            assert current.ref.decision_index is not None
            self.retire_undispatched_action(
                current.ref.decision_group_id, current.ref.decision_index
            )

    def retire_undispatched_action(self, group_id: str, index: int) -> None:
        """Close the proven unclaimed Action and the group's remaining unissued tail."""
        group = self._group(group_id)
        if group is None or not 0 <= index < len(group.effective_decisions):
            raise RunFactConflict(
                "runtime.action.missing", "Unclaimed intent lost its original Action."
            )
        group = replace(
            group,
            dispatch_closed=True,
            dispatch_started=tuple(value for value in group.dispatch_started if value != index),
        )
        self._groups[group_id] = group
        kind = group.effective_decisions[index].kind
        result = DecisionResult(
            index,
            kind,
            "failed",
            not_dispatched=kind in {"tool_call", "device_action"},
            updated_at=self._occurred_at,
        )
        self.put_group(group.with_result(result, occurred_at=self._occurred_at))
        self.retire_unissued_decisions(
            (group_id,),
            StructuredError(
                "runtime.control_invalidated",
                "Dispatch permission closed before provider entry.",
                source="runtime",
            ),
        )

    def set_action_result(self, change: f.SetActionResult) -> None:
        """Keep original Action identity and refine only from canonical Operation evidence."""
        group = self._group(change.group_id)
        result = change.result
        if (
            group is None
            or result.decision_index >= len(group.effective_decisions)
            or result.decision_index not in group.dispatch_started
            or group.effective_decisions[result.decision_index].kind != result.kind
        ):
            raise RunFactConflict(
                "runtime.action.identity_conflict", "Return does not identify an admitted Action."
            )
        current = next(
            (item for item in group.results if item.decision_index == result.decision_index), None
        )
        if result.operation is not None:
            record = self._operation(result.operation.operation_id)
            if record is None or (record.ref.decision_group_id, record.ref.decision_index) != (
                group.group_id,
                result.decision_index,
            ):
                raise RunFactConflict(
                    "runtime.action.operation_conflict",
                    "Return changed the original Action execution.",
                )
            result = compose_decision_result(result, record)
        elif current is not None and current.status != "pending":
            original = (current.kind, current.status, current.result, current.error)
            incoming = (result.kind, result.status, result.result, result.error)
            if original != incoming:
                raise RunFactConflict(
                    "runtime.action.result_conflict",
                    "Synchronous Action already has another result.",
                )
            return
        self.put_group(group.with_result(result, occurred_at=self._occurred_at))

    def put_proposal(self, record: ProposalRecord) -> None:
        """Apply the existing input and group-binding invariants to one iteration."""
        require_identity(record.iteration_id)
        if type(record.input_revision) is not int:
            raise ValueError("Proposal input revision must be a plain integer.")
        current = self._proposals.get(record.iteration_id) or self._original_proposal(
            record.iteration_id
        )
        local = replace(self._header.local_state(), proposal_records=(current,) if current else ())
        updated = local.with_proposal_record(record)
        staged = updated.proposal_records[0]
        if (
            current is None
            or replace(staged, disposition_revision=current.disposition_revision) != current
        ):
            staged = replace(staged, disposition_revision=self._facts.revision + 1)
        else:
            staged = current
        if (
            self._header.mailbox.active_wait is not None
            and (current is None or current.status == "planning")
            and staged.status in {"accepted", "waited"}
            and staged.decisions
            and (staged.decisions[0].kind != "wait" or not staged.decisions[0].payload_mapping())
        ):
            self._stage_header(mailbox=replace(self._header.mailbox, active_wait=None))
        if self._header.status not in TERMINAL_RUN_STATUSES:
            self._waiting.admit(current, staged, self._admission_mailbox)
        self._proposals[record.iteration_id] = staged

    def claim_dispatch(
        self, group_id: str, decision_index: int, finish_result: DecisionResult | None = None
    ) -> None:
        """Claim entry once without losing concurrent decisions in the same group."""
        require_identity(group_id)
        group = self._group(group_id)
        if type(decision_index) is not int or decision_index < 0:
            raise ValueError("Dispatch decision index must be a nonnegative integer.")
        if group is None:
            return
        if decision_index >= len(group.decisions):
            raise ValueError("Dispatch decision index is outside the original proposal.")
        if group.dispatch_closed or decision_index in group.dispatch_started:
            return
        if any(
            result.decision_index == decision_index and result.not_dispatched
            for result in group.results
        ):
            return
        if finish_result is not None and (
            group.effective_decisions[decision_index].kind != "finish"
            or finish_result.kind != "finish"
            or finish_result.decision_index != decision_index
            or finish_result.operation is not None
            or finish_result.status not in {"succeeded", "failed"}
        ):
            raise ValueError("Local completion must identify this original finish Action.")
        self.put_group(replace(group, dispatch_started=(*group.dispatch_started, decision_index)))
        if finish_result is not None:
            self.set_action_result(f.SetActionResult(group_id, finish_result))

    def set_plan(self, plan: RunPlan | None) -> None:
        """Normalize one plan using the same domain rule as complete RunState."""
        updated = self._header.local_state().with_plan(plan=plan)
        self._stage_header(active_plan=updated.active_plan)

    def set_evaluation_input(self, actual_input: Mapping[str, object]) -> None:
        """Fix original evaluation evidence before external code can run or cancellation settle."""
        if self._header.status in TERMINAL_RUN_STATUSES:
            raise ValueError("Cannot replace evaluation input after terminal commit.")
        if actual_input.get("run_id") != self._header.run_id:
            raise ValueError("Evaluation input must belong to this Run.")
        group_id = actual_input.get("finish_group_id")
        if not isinstance(group_id, str):
            raise ValueError("Evaluation input requires its original finish group identity.")
        require_identity(group_id)
        group = self._group(group_id)
        if group is None or group.finish_result() is None:
            raise ValueError("Evaluation input requires its original finish Action.")
        previous = self._header.evaluation_input
        if (
            previous is not None
            and previous.get("finish_group_id") == actual_input.get("finish_group_id")
            and previous != actual_input
        ):
            raise ValueError("Original evaluation input cannot change.")
        self._stage_header(evaluation_input=freeze_json_mapping(actual_input))
        digest = stable_json_hash(actual_input)
        retained = group.evaluation.get("input_digest")
        if retained is not None and retained != digest:
            raise ValueError("Original finish evaluation input cannot change.")
        if retained is None:
            self.put_group(
                replace(
                    group,
                    evaluation={
                        **group.evaluation,
                        "evaluation_id": group_id,
                        "evaluation_input": actual_input,
                        "input_digest": digest,
                    },
                    evaluation_sequence=group.evaluation_sequence + 1,
                )
            )

    def set_assessment(self, assessment: RunAssessment) -> None:
        """Retain one assessment and bounded feedback without treating success as new input."""
        current = self._header.latest_assessment
        if current is not None and current.evaluation_id == assessment.evaluation_id:
            if current != assessment:
                raise ValueError("An evaluation identity cannot be reused with different evidence.")
            return
        if assessment.context.run_id != self._header.run_id:
            raise ValueError("Evaluation must belong to the original Run.")
        self.set_evaluation_input(assessment.evaluation_input)
        self._stage_header(latest_assessment=assessment)
        if (
            not assessment.succeeded
            and assessment.invalidation_error is None
            and assessment.error is None
        ):
            group = self._group(assessment.evaluation_id)
            record = (
                self._original_proposal(group.iteration_id)
                if group and group.iteration_id
                else None
            )
            if record is not None and record.status == "accepted":
                self.put_proposal(
                    replace(record, status="discarded", reason_code="outcome_not_proven")
                )
        if assessment.invalidation_error is not None:
            self._record_evaluation_invalidation(
                assessment.evaluation_id, assessment.invalidation_error
            )
        if (
            not assessment.succeeded
            and assessment.error is None
            and (
                current is None
                or self._header.planning_input_revision > self._header.assessment_feedback_revision
            )
        ):
            revision = self._header.planning_input_revision + 1
            self._stage_header(
                planning_input_revision=revision, assessment_feedback_revision=revision
            )

    def invalidate_assessment(self, evaluation_id: str, error: StructuredError) -> None:
        """Retire a candidate without rewriting its original evidence or actual input."""
        assessment = self._header.latest_assessment
        if assessment is None or assessment.evaluation_id != evaluation_id:
            original = self._header.evaluation_input
            if original is not None and original.get("finish_group_id") == evaluation_id:
                # An uncalled evaluator has no assessment to project. The actual
                # changed input already funds replanning; disposition cannot fund it again.
                self._record_evaluation_invalidation(evaluation_id, error)
            return
        if assessment.invalidation_error is not None:
            return
        self._record_evaluation_invalidation(evaluation_id, error)
        revision = self._header.planning_input_revision + 1
        self._stage_header(
            latest_assessment=replace(assessment, invalidation_error=error),
            planning_input_revision=revision,
            assessment_feedback_revision=revision,
        )

    def _record_evaluation_invalidation(self, group_id: str, error: StructuredError) -> None:
        """Retain invalid evidence and correct its original Proposal in the same change."""
        group = self._group(group_id)
        if group is None:
            return
        if "invalidation" not in group.evaluation and "invalidation_digest" not in group.evaluation:
            self.put_group(
                replace(
                    group,
                    evaluation={**group.evaluation, "invalidation": to_json_dict(error)},
                    evaluation_sequence=group.evaluation_sequence + 1,
                )
            )
        proposal = (
            self._proposals.get(group.iteration_id) or self._original_proposal(group.iteration_id)
            if group.iteration_id is not None
            else next(
                (
                    item
                    for item in self._facts.proposals.values()
                    if item is not None and item.group_id == group_id
                ),
                None,
            )
        )
        if proposal is not None and proposal.status == "accepted":
            reason: ProposalReason = (
                "control_invalidated"
                if error.code.endswith("control_invalidated")
                else "input_changed"
            )
            self.put_proposal(
                replace(proposal, status="discarded", reason_code=reason, error=error)
            )

    def set_status_and_result(
        self,
        status: RunStatus,
        result: RunResult | None = None,
        *,
        last_error: StructuredError | None | Unset = f.UNSET,
    ) -> None:
        """Stage status/result consistently; omitted error retains the previous value."""
        if status in TERMINAL_RUN_STATUSES and self._header.mailbox.active_wait is not None:
            self._stage_header(mailbox=replace(self._header.mailbox, active_wait=None))
        self._stage_header(status=status)
        if status in TERMINAL_RUN_STATUSES:
            self._waiting.end("run_terminal")
            self.set_wake(None)
        if not isinstance(last_error, Unset):
            self._stage_header(last_error=last_error)
        if result is not None:
            if status in TERMINAL_RUN_STATUSES:
                self._stage_header(terminal_world=result.terminal_world)
            self._result = replace(
                result,
                evaluation_input=self._header.evaluation_input,
                output={
                    **result.output,
                    **(
                        {"outcome_assessment": self._header.latest_assessment.feedback()}
                        if self._header.latest_assessment
                        else {}
                    ),
                },
            )
        elif self._result is not None:
            self._result = replace(self._result, status=status)

    def record_soft_anomaly(self, report: AnomalyReport) -> None:
        """Retain the latest accepted revision and fund exactly one ordinary input."""
        reports = self._header.soft_anomalies
        if not self._anomaly_changed(report):
            return
        self._stage_header(
            recovery_anomalies=tuple(
                item
                for item in self._header.recovery_anomalies
                if item.anomaly_id != report.anomaly_id
            ),
            soft_anomalies=(
                *tuple(item for item in reports if item.anomaly_id != report.anomaly_id),
                report,
            ),
        )
        self.set_planning(
            input_revision=self._header.planning_input_revision + 1,
            non_result_revision=self._header.planning_input_revision + 1,
        )

    def record_recovery_anomaly(self, report: AnomalyReport) -> None:
        reports = self._header.recovery_anomalies
        if not self._anomaly_changed(report):
            return
        self._stage_header(
            recovery_anomalies=(
                *tuple(item for item in reports if item.anomaly_id != report.anomaly_id),
                report,
            ),
            soft_anomalies=tuple(
                item for item in self._header.soft_anomalies if item.anomaly_id != report.anomaly_id
            ),
        )

    def _anomaly_changed(self, report: AnomalyReport) -> bool:
        if report.run_id is not None and report.run_id != self._header.run_id:
            raise RunFactConflict(
                "runtime.anomaly.source_conflict", "Original anomaly belongs to another Run."
            )
        previous = next(
            (
                item
                for item in (*self._header.recovery_anomalies, *self._header.soft_anomalies)
                if item.anomaly_id == report.anomaly_id
            ),
            None,
        )
        status = arbitrate_anomaly(previous, report)
        if status == "rejected":
            raise RunFactConflict(
                "runtime.anomaly.source_conflict",
                "Original anomaly source identity or revision content conflicts.",
            )
        return status == "accepted"

    def set_wake(self, reservation: WakeReservation | None) -> None:
        """Replace the original absolute reservation intent without creating a timer."""
        self._stage_header(wake_reservation=reservation)

    def count_control_call(self) -> None:
        """Charge a control call in the same transaction as final admission."""
        self._stage_header(control_calls=self._header.control_calls + 1)

    def set_iteration(self, index: int) -> None:
        """Stage a nonnegative iteration count, validated before publication."""
        self._stage_header(iteration_index=index)

    def set_planning(
        self,
        *,
        consumed_revision: int | None = None,
        input_revision: int | None = None,
        non_result_revision: int | None = None,
    ) -> None:
        """Stage explicit revisions, coalescing automatic external-input increments."""
        values = {
            key: value
            for key, value in (
                ("planning_consumed_revision", consumed_revision),
                ("planning_input_revision", input_revision),
                ("planning_non_result_revision", non_result_revision),
            )
            if value is not None
        }
        self._stage_header(**values)

    def _apply_evidence(self, change: f.RunChange) -> bool:
        """Apply operation, planning and assessment evidence from the finite union."""
        if isinstance(change, f.MergeOperation):
            self.merge_operation(
                change.record,
                reject_conflict=change.reject_conflict,
                only_if_absent=change.only_if_absent,
            )
        elif isinstance(change, f.ApplyOperationUpdate):
            current = self._operation(change.update.operation_id)
            if current is None:
                raise RunFactConflict(
                    "runtime.operation.not_pending", "Original Operation is unavailable."
                )
            transition = apply_operation_update(current, change.update)
            if change.mode == "local_uncertainty":
                transition = apply_operation_local_uncertainty(
                    current, updated_at=change.update.updated_at
                )
            elif change.mode == "retained_stop":
                transition = apply_retained_operation_stop(
                    current, updated_at=change.update.updated_at
                )
            elif change.mode != "remote":
                raise ValueError("Unknown Operation evidence mode.")
            if transition.status == "conflict" and change.reject_conflict:
                raise RunFactConflict(
                    "runtime.operation.update_conflict", "Conflicting Operation fact."
                )
            self.apply_operation_transition(current, transition)
        elif isinstance(change, f.ApplyDeviceStop):
            current = self._operation(change.operation.operation_id)
            if current is None:
                raise RunFactConflict(
                    "runtime.operation.not_pending", "Original Operation is unavailable."
                )
            self.apply_operation_transition(
                current, apply_device_stop_evidence(current, change.operation, change.proof)
            )
        elif isinstance(change, (f.ApplyDeviceEffectVerification, f.ApplyAppDeviceEffectInference)):
            current = self._operation(change.operation.operation_id)
            if current is None:
                raise RunFactConflict(
                    "runtime.operation.not_pending", "Original Operation is unavailable."
                )
            self.apply_operation_transition(
                current,
                apply_device_effect_verification(current, change.operation, change.proof)
                if isinstance(change, f.ApplyDeviceEffectVerification)
                else apply_app_device_effect_inference(current, change.operation, change.proof),
            )
        elif isinstance(change, f.MarkToolInvocationExited):
            self._mark_tool_invocation_exited(change.operation)
        elif isinstance(change, f.RecordDeviceQueryRead):
            current = self._operation(change.operation.operation_id)
            if current is None:
                raise RunFactConflict(
                    "runtime.device_query.witness_conflict", "Read source changed."
                )
            transition = apply_device_query_read(
                current,
                change.operation,
                change.result_digest,
                source_evidence=change.source_evidence,
            )
            if transition.status == "conflict":
                raise RunFactConflict(
                    "runtime.device_query.witness_conflict", "Read source changed."
                )
            self.apply_operation_transition(current, transition)
        elif isinstance(change, f.ApplyOperationTransition):
            self.apply_operation_transition(change.current, change.transition)
        elif isinstance(change, f.BindOperation):
            self.bind_operation(change.operation)
        elif isinstance(change, f.RetireUndispatchedOperation):
            self._retire_undispatched_operation(change)
        elif isinstance(change, f.RetireUndispatchedAction):
            self.retire_undispatched_action(change.group_id, change.decision_index)
        elif isinstance(change, f.RegisterOperation):
            self.register_operation(change.operation)
        elif isinstance(change, f.RegisterApproval):
            self.register_approval(change)
        elif isinstance(change, f.PutGroup):
            self.put_group(change.group, reviewed=change.reviewed)
        elif isinstance(change, f.SetActionResult):
            self.set_action_result(change)
        elif isinstance(change, f.ClaimDispatch):
            self.claim_dispatch(change.group_id, change.decision_index, change.finish_result)
        elif isinstance(change, f.DiscardUncalledProposal):
            proposal = self._proposals.get(change.iteration_id) or self._original_proposal(
                change.iteration_id
            )
            if (
                proposal is None
                or proposal.input_revision != change.input_revision
                or proposal.candidate_output is not None
                or proposal.error is not None
                or not (
                    proposal.status == "planning"
                    or proposal.status == "discarded"
                    and proposal.reason_code == "not_called"
                )
            ):
                raise RunFactConflict(
                    "runtime.proposal.input_conflict", "Uncalled planner input no longer matches."
                )
            self.put_proposal(replace(proposal, status="discarded", reason_code="not_called"))
        elif isinstance(change, f.RetainProposalOutput):
            proposal = self._proposals.get(change.iteration_id) or self._original_proposal(
                change.iteration_id
            )
            if proposal is None or proposal.input_revision != change.input_revision:
                raise RunFactConflict(
                    "runtime.proposal.input_conflict", "Return changed its original planner input."
                )
            if (
                proposal.candidate_output is not None
                and proposal.candidate_output != change.candidate_output
            ):
                raise RunFactConflict(
                    "runtime.proposal.output_conflict",
                    "Planner already returned another candidate.",
                )
            self.put_proposal(
                replace(
                    proposal,
                    candidate_output=change.candidate_output,
                    error=change.error or proposal.error,
                )
            )
        elif isinstance(change, f.RetainEvaluationOutput):
            assessment = change.assessment
            group = self._group(assessment.evaluation_id)
            if group is None:
                raise RunFactConflict(
                    "runtime.evaluation.input_conflict", "Evaluator lost its original finish group."
                )
            from lagrange_os.common.serialization import to_json_value

            completion = {
                "results": to_json_value(assessment.results),
                "completed_at": assessment.completed_at,
                "error": to_json_value(assessment.error),
            }
            existing = group.evaluation.get("completion")
            if existing is not None and existing != completion:
                raise RunFactConflict(
                    "runtime.evaluation.output_conflict",
                    "Evaluator already returned another completion.",
                )
            if existing is None:
                self.put_group(
                    replace(
                        group,
                        evaluation={**group.evaluation, "completion": completion},
                        evaluation_sequence=group.evaluation_sequence + 1,
                    )
                )
        elif isinstance(change, f.PutProposal):
            self.put_proposal(change.record)
        elif isinstance(change, f.SetPlan):
            self.set_plan(change.plan)
        elif isinstance(change, f.SetEvaluationInput):
            self.set_evaluation_input(change.actual_input)
        elif isinstance(change, f.SetAssessment):
            self.set_assessment(change.assessment)
        elif isinstance(change, f.InvalidateAssessment):
            self.invalidate_assessment(change.evaluation_id, change.error)
        elif isinstance(change, f.RetireUnissuedDecisions):
            self.retire_unissued_decisions(change.group_ids, change.error)
        else:
            return False
        return True

    def retire_unissued_decisions(self, group_ids: tuple[str, ...], error: StructuredError) -> None:
        """Close the explicit groups while retaining all issued execution evidence."""
        for group_id in group_ids:
            group = self._group(group_id)
            if group is None:
                raise KeyError(group_id)
            local = self._local(group=group, related=True)
            updated = local.retire_unissued_decisions(
                group_id, error, occurred_at=self._occurred_at
            )
            self.put_group(updated.decision_groups[0])

    def _initialize_execution_budget(self, change: f.InitializeExecutionBudget) -> None:
        base = normalize_iso(change.base_soft_deadline_at, "base_soft_deadline_at")
        hard = change.hard_delegate_deadline_at
        hard = normalize_iso(hard, "hard_delegate_deadline_at") if hard is not None else None
        original = self._header.base_soft_deadline_at
        if original is not None:
            if (base, hard, change.root_paused_offset_at_start) != (
                original,
                self._header.hard_delegate_deadline_at,
                self._header.root_paused_offset_at_start,
            ):
                raise ValueError("Original Run budget baselines cannot change.")
            return
        self._stage_header(
            base_soft_deadline_at=base,
            hard_delegate_deadline_at=hard,
            root_paused_offset_at_start=change.root_paused_offset_at_start,
            execution_deadline_at=earliest_deadline(
                self._header.execution_deadline_at, earliest_deadline(base, hard)
            ),
        )

    def _credit_paused_budget(self, change: f.CreditPausedBudget) -> None:
        if self._header.parent_run_id is not None:
            raise ValueError("Only the Root Run owns cumulative budget credit.")
        if change.budget_version != self._header.budget_version:
            self._stage_header(
                budget_version=change.budget_version,
                paused_budget_total_s=change.paused_budget_total_s,
            )
        elif change.paused_budget_total_s != self._header.paused_budget_total_s:
            raise ValueError("The same Run budget version requires the original credit.")

    def apply(self, change: f.RunChange) -> None:
        """Dispatch only the closed set of domain intent types."""
        if self._apply_evidence(change):
            return
        if isinstance(change, f.SetRunOutcome):
            self.set_status_and_result(change.status, change.result, last_error=change.last_error)
            if change.confirmed_finish_iteration_id is not None:
                if change.status not in TERMINAL_RUN_STATUSES:
                    raise ValueError("A finish confirmation requires a terminal Run outcome.")
                self._stage_header(
                    confirmed_finish_iteration_id=change.confirmed_finish_iteration_id
                )
        elif isinstance(change, f.SetExtensionSnapshot):
            if self._header.extension_snapshot_id not in {None, change.snapshot_id}:
                raise ValueError("Actual extension activation cannot be replaced.")
            self._stage_header(extension_snapshot_id=change.snapshot_id)
        elif isinstance(change, f.SetExecutionDeadline):
            deadline = normalize_iso(change.deadline_at, "execution_deadline_at")
            old = self._header.execution_deadline_at
            if old is None or parse_iso(deadline, "deadline") < parse_iso(old, "deadline"):
                self._stage_header(execution_deadline_at=deadline)
        elif isinstance(change, f.InitializeExecutionBudget):
            self._initialize_execution_budget(change)
        elif isinstance(change, f.CreditPausedBudget):
            self._credit_paused_budget(change)
        elif isinstance(change, f.RecordSoftAnomaly):
            self.record_soft_anomaly(change.report)
        elif isinstance(change, f.RecordRecoveryAnomaly):
            self.record_recovery_anomaly(change.report)
        elif isinstance(change, f.SetWake):
            self.set_wake(change.reservation)
        elif isinstance(change, f.ConfirmLoopFeedback):
            if change.revision > self._facts.revision or change.revision < 1:
                raise ValueError("Loop receipt refers to an uncommitted disposition.")
            self._stage_header(
                loop_feedback_revision=max(self._header.loop_feedback_revision, change.revision)
            )
        elif isinstance(change, f.SetMailbox):
            self._waiting.mailbox(self._header.mailbox, change.mailbox, self._header.parent_run_id)
            self._stage_header(mailbox=change.mailbox)
        elif isinstance(change, f.AcknowledgeInputs):
            mailbox = self._header.mailbox
            if set(change.message_ids) - {message.message_id for message in mailbox.inputs}:
                raise ValueError("Input ACK names an unknown receiver message.")
            consumed = tuple(dict.fromkeys((*mailbox.consumed, *change.message_ids)))
            self._stage_header(mailbox=replace(mailbox, consumed=consumed))
        elif isinstance(change, f.CountControlCall):
            self.count_control_call()
        elif isinstance(change, f.SetIteration):
            self.set_iteration(change.index)
        elif isinstance(change, f.SetPlanning):
            self.set_planning(
                consumed_revision=change.consumed_revision,
                input_revision=change.input_revision,
                non_result_revision=change.non_result_revision,
            )
        elif isinstance(change, f.SetRecoveryEvidence):
            self._stage_header(
                recovery_anomalies=change.anomalies, recovery_verifications=change.verifications
            )
        elif isinstance(change, f.SetEscalations):
            for escalation in change.escalations:
                require_identity(escalation.operation_id)
            self._stage_header(guardrail_review_escalations=change.escalations)
        elif isinstance(change, f.SetMetadata):
            self._stage_header(metadata=freeze_json_mapping(change.metadata))
        else:
            raise TypeError("Unsupported Run change intent.")

    def finish(self) -> tuple[f.RunFactChanges, RunMutationResult]:
        """Validate and detach one finite delta without publishing any canonical state."""
        facts = self._facts
        if self._header.status in TERMINAL_RUN_STATUSES:
            self._waiting.end("run_terminal")
        if self._waiting.waiting != self._header.waiting:
            self._stage_header(waiting=self._waiting.waiting)
        effective = any(
            operation_planning_fact(facts.operations[key]) != operation_planning_fact(record)
            or (
                previous.verified_effect
                if (previous := facts.operations[key]) is not None
                else None
            )
            != record.verified_effect
            for key, record in self._operations.items()
        )
        effective = effective or any(
            decision_planning_facts(facts.groups[key]) != decision_planning_facts(group)
            for key, group in self._groups.items()
        )
        non_result = self._header.recovery_anomalies != facts.header.recovery_anomalies
        revision = max(
            self._header.planning_input_revision,
            facts.header.planning_input_revision + int(effective or non_result),
        )
        self._stage_header(planning_input_revision=revision)
        if non_result:
            self._stage_header(planning_non_result_revision=revision)
        self._header.validate_transition(facts.header, self._result)
        if facts.header.status in TERMINAL_RUN_STATUSES and self._result != facts.result:
            raise ValueError("Committed terminal Run result cannot be replaced.")
        self._operations = {
            key: record
            for key, record in self._operations.items()
            if not _operation_records_equal(record, facts.operations.get(key))
        }
        self._groups = {
            key: group for key, group in self._groups.items() if group != facts.groups[key]
        }
        self._proposals = {
            key: record for key, record in self._proposals.items() if record != facts.proposals[key]
        }
        header_changed = self._header != facts.header
        result_changed = self._result != facts.result
        delta = f.RunFactChanges(
            self._header if header_changed else None,
            self._result if result_changed else None,
            result_changed,
            tuple(self._operations.values()),
            tuple(self._groups.values()),
            tuple(self._proposals.values()),
            self._waiting.updates,
        )
        receipt = mutation_result(facts, delta, self._read_ids)
        return deep_copy_contract_value(delta), deep_copy_contract_value(receipt)


def _operation_records_equal(left: OperationRecord, right: OperationRecord | None) -> bool:
    if right is None:
        return False
    if left is right:
        return True
    if (
        left.ref.status != right.ref.status
        or left.settlement_basis != right.settlement_basis
        or left.outcome != right.outcome
        or left.stop_confirmed != right.stop_confirmed
        or left.software_invocation_exited != right.software_invocation_exited
        or left.ref != right.ref
        or left.source_evidence != right.source_evidence
        or left.verified_stop != right.verified_stop
        or left.verified_effect != right.verified_effect
        or left.app_effect_inference != right.app_effect_inference
        or left.device_query_read_digest != right.device_query_read_digest
    ):
        return False
    if (
        left.result is right.result
        and left.progress is right.progress
        and left.error is right.error
    ):
        return True
    return stable_json_hash({"v": left}) == stable_json_hash({"v": right})


def apply_run_changes(
    facts: f.RunFactSlice, changes: f.RunChanges
) -> tuple[f.RunFactChanges, RunMutationResult]:
    """Calculate domain replacements and evidence; missing reads/conflicts publish nothing.

    The coordinator performs any I/O, retries and CAS outside this function and
    publishes the returned receipt only after the storage commit is confirmed.
    """
    mailbox = next(
        (
            change.mailbox
            for change in reversed(changes.changes)
            if isinstance(change, f.SetMailbox)
        ),
        facts.header.mailbox,
    )
    transition = _Transition(facts, changes.occurred_at, mailbox)
    for change in changes.changes:
        transition.apply(change)
    return transition.finish()


def _validate_operation_identity(ref: OperationRef) -> None:
    require_identity(ref.operation_id)
    require_identity(ref.run_id)
    if ref.device_id is not None:
        require_identity(ref.device_id)
    if ref.decision_group_id is not None:
        require_identity(ref.decision_group_id)
    if ref.decision_index is not None and type(ref.decision_index) is not int:
        raise ValueError("Operation decision index must be a plain integer.")
