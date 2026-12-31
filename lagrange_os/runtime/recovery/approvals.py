"""Retire obsolete approval authority through finite canonical facts."""

from __future__ import annotations

from typing import TYPE_CHECKING

from lagrange_os.common.payloads import runtime_error
from lagrange_os.common.time import now_iso
from lagrange_os.harness.operations.contracts import (
    OperationRecord,
    OperationStatusUpdate,
)
from lagrange_os.harness.session.decision_groups import decision_action_id
from lagrange_os.harness.session.facts import (
    ApplyOperationUpdate,
    RetireUnissuedDecisions,
    RunChange,
    RunChanges,
    RunReadSet,
    SetEscalations,
)
from lagrange_os.harness.session.run_state import is_guardrail_approval_operation
from lagrange_os.runtime.recovery.scope import RecoveryEvidence

if TYPE_CHECKING:
    from lagrange_os.runtime.facade.agent_runtime import AgentRuntime


def _ready_to_retire(
    runtime: AgentRuntime, run_id: str, obsolete: tuple[OperationRecord, ...]
) -> tuple[OperationRecord, ...]:
    """Leave unclaimed registrations to their writer before clearing their associations."""
    pending = {
        record.ref.operation_id
        for record in obsolete
        if record.ref.status == "pending" and record.source_evidence is None
    }
    if not pending:
        return obsolete
    deferred = set()
    calls = runtime._control.calls
    for original in calls.invocations(run_id):
        if (
            original.dispatched
            or original.ticket.run_id != run_id
            or original.request.operation_id not in pending
        ):
            continue
        sealed = calls.seal_invocation(original.ticket)
        if sealed is not None and not sealed.dispatched:
            deferred.add(original.request.operation_id)
    return tuple(record for record in obsolete if record.ref.operation_id not in deferred)


def retire_stale_approvals(runtime: AgentRuntime, evidence: RecoveryEvidence) -> bool:
    """Old provider tasks cannot grant a new generation authority even if cancellation fails."""
    changed = False
    for facts in evidence.facts:
        escalations = facts.header.guardrail_review_escalations
        records = tuple(facts.operations[item.operation_id] for item in escalations)
        groups = tuple(
            dict.fromkeys(
                record.ref.decision_group_id
                for record in records
                if record is not None and record.ref.decision_group_id is not None
            )
        )
        if not groups:
            continue
        related = runtime._state_port.read_facts(
            facts.header.run_id,
            RunReadSet(group_ids=groups),
            expected_revision=facts.revision,
        )
        obsolete = tuple(
            record
            for record in records
            if record is not None
            and is_guardrail_approval_operation(record.ref)
            and record.ref.decision_group_id is not None
            and (group := related.groups[record.ref.decision_group_id]) is not None
            and (
                group.root_run_id != evidence.root_run_id
                or group.control_generation != evidence.generation
            )
        )
        obsolete = _ready_to_retire(runtime, facts.header.run_id, obsolete)
        if not obsolete:
            continue
        occurred_at = now_iso()
        error = runtime_error(
            "runtime.approval.control_invalidated",
            "The original approval belongs to an obsolete execution generation.",
        )
        retired = {record.ref.operation_id for record in obsolete}
        changes: list[RunChange] = [
            RetireUnissuedDecisions(
                tuple(
                    dict.fromkeys(
                        record.ref.decision_group_id
                        for record in obsolete
                        if record.ref.decision_group_id is not None
                    )
                ),
                error,
            )
        ]
        changes.extend(
            ApplyOperationUpdate(
                OperationStatusUpdate(
                    record.ref.run_id,
                    record.ref.operation_id,
                    record.ref.kind,
                    "unknown",
                    dispatch_epoch=record.ref.dispatch_epoch,
                    updated_at=occurred_at,
                ),
                mode="local_uncertainty",
            )
            for record in obsolete
            if record.ref.status == "pending"
        )
        changes.append(
            SetEscalations(tuple(item for item in escalations if item.operation_id not in retired))
        )
        receipt = runtime._state_port.apply(
            facts.header.run_id,
            RunChanges(tuple(changes), occurred_at),
            expected_revision=facts.revision,
        )
        changed = changed or receipt.changed
    return changed


def blocking_records(evidence: RecoveryEvidence) -> tuple[OperationRecord, ...]:
    """Retired review authority is distinct from actual provider-owner exit."""
    active_approvals = {
        item.operation_id
        for facts in evidence.facts
        for item in facts.header.guardrail_review_escalations
    }
    children = {facts.header.run_id: facts.header for facts in evidence.facts}
    delegated = {
        record.ref.operation_id
        for record in evidence.records
        if record.ref.kind == "delegation"
        and (child := children.get(record.ref.target_id)) is not None
        and child.parent_run_id == record.ref.run_id
        and record.ref.decision_group_id is not None
        and record.ref.decision_index is not None
        and child.trigger_action_id
        == decision_action_id(record.ref.decision_group_id, record.ref.decision_index)
    }
    return tuple(
        record
        for record in evidence.records
        if not (
            is_guardrail_approval_operation(record.ref)
            and record.ref.operation_id not in active_approvals
        )
        and record.ref.operation_id not in delegated
    )
