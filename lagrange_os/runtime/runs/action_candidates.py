"""Bounded Action originals built from the same candidate facts as their atomic commit."""

from collections.abc import Iterable, Mapping
from dataclasses import replace

from lagrange_os.harness.observability.action_projection import (
    ActionProjectionContext,
    action_context_key,
)
from lagrange_os.harness.observability.execution_reporting import action_record_from_facts
from lagrange_os.harness.operations.contracts import OperationRecord
from lagrange_os.harness.session.decision_groups import DecisionGroup
from lagrange_os.harness.session.facts import RunFactChanges, RunFactSlice, RunReadSet
from lagrange_os.harness.session.reporting import ActionRecord


def report_reads(facts: RunFactSlice, changes: RunFactChanges, reads: RunReadSet) -> RunReadSet:
    """Expand only changed Action groups and explicit query/cancel target associations."""
    groups = dict.fromkeys(reads.group_ids)
    related = dict.fromkeys(reads.related_group_ids)
    operations = dict.fromkeys(reads.operation_ids)
    proposals = dict.fromkeys(reads.proposal_ids)
    for group in changes.groups:
        groups[group.group_id] = None
        related[group.group_id] = None
        if group.iteration_id is not None:
            proposals[group.iteration_id] = None
        for decision in group.effective_decisions:
            if decision.kind in {"query_operation", "cancel_operation"}:
                target = decision.payload_mapping().get("target_action_id")
                if isinstance(target, str) and (identity := _target_identity(target)) is not None:
                    groups[identity[0]] = None
                    related[identity[0]] = None
    for group_id in related:
        operations.update(dict.fromkeys(facts.group_operation_ids.get(group_id, ())))
    originals = (facts.groups.get(group_id) for group_id in related)
    for related_group in (*originals, *changes.groups):
        if related_group is not None:
            operations.update(
                dict.fromkeys(
                    result.operation.operation_id
                    for result in related_group.results
                    if result.operation is not None
                )
            )
    return replace(
        reads,
        group_ids=tuple(groups),
        related_group_ids=tuple(related),
        operation_ids=tuple(operations),
        proposal_ids=tuple(proposals),
    )


def action_records(facts: RunFactSlice, changes: RunFactChanges) -> tuple[ActionRecord, ...]:
    """Build complete Action versions without consulting current World or later Run state."""
    groups = {**facts.groups, **{group.group_id: group for group in changes.groups}}
    operations = {
        **facts.operations,
        **{record.ref.operation_id: record for record in changes.operations},
    }
    proposals = {**facts.proposals, **{record.iteration_id: record for record in changes.proposals}}
    records = []
    for group in changes.groups:
        proposal = (
            proposals.get(group.iteration_id)
            if group.iteration_id is not None
            else next(
                (
                    item
                    for item in proposals.values()
                    if item is not None and item.group_id == group.group_id
                ),
                None,
            )
        )
        iteration_id = group.iteration_id or (proposal.iteration_id if proposal else None)
        if iteration_id is None:
            raise ValueError("Action reporting requires its original planning iteration identity.")
        original_input = proposal.actual_input if proposal is not None else None
        context = ActionProjectionContext(iteration_id, _original_devices(original_input))
        for index in _changed_action_indexes(facts.groups.get(group.group_id), group, changes):
            related = _action_operations(group, index, groups, operations)
            records.append(
                action_record_from_facts(
                    run_id=facts.header.run_id,
                    group=group,
                    decision_index=index,
                    context_key=action_context_key(group, index, context),
                    operations=related,
                )
            )
    return tuple(records)


def _changed_action_indexes(
    previous: DecisionGroup | None, group: DecisionGroup, changes: RunFactChanges
) -> Iterable[int]:
    """Keep each original unchanged sibling Action when only Operation results advanced."""
    indexes = range(len(group.decisions))
    if (
        previous is None
        or not changes.operations
        or changes.proposals
        or replace(previous, results=group.results, status=group.status) != group
    ):
        return indexes
    before = {item.decision_index: item for item in previous.results}
    after = {item.decision_index: item for item in group.results}
    touched = {item.ref.operation_id for item in changes.operations}
    return tuple(
        index
        for index in indexes
        if group.effective_decisions[index].kind in {"query_operation", "cancel_operation"}
        or before.get(index) != after.get(index)
        or (
            (result := after.get(index)) is not None
            and result.operation is not None
            and result.operation.operation_id in touched
        )
    )


def _original_devices(actual_input: Mapping[str, object] | None) -> dict[str, str]:
    values = actual_input.get("run_devices", ()) if actual_input is not None else ()
    if not isinstance(values, (list, tuple)):
        raise ValueError("Original planning run_devices must be a sequence.")
    devices = {}
    for value in values:
        if isinstance(value, Mapping) and isinstance(key := value.get("device_id"), str):
            devices[key] = key
    return devices


def _target_identity(action_id: str) -> tuple[str, int] | None:
    group_id, separator, index = action_id.rpartition(":action:")
    return (group_id, int(index)) if separator and index.isdecimal() else None


def _action_operations(
    group: DecisionGroup,
    index: int,
    groups: Mapping[str, DecisionGroup | None],
    operations: Mapping[str, OperationRecord | None],
) -> tuple[OperationRecord, ...]:
    ids = {
        result.operation.operation_id
        for result in group.results
        if result.decision_index == index and result.operation is not None
    }
    decision = group.effective_decisions[index]
    if decision.kind in {"query_operation", "cancel_operation"}:
        target = decision.payload_mapping().get("target_action_id")
        identity = _target_identity(target) if isinstance(target, str) else None
        target_group = groups[identity[0]] if identity is not None else None
        if target_group is not None and identity is not None:
            ids.update(
                result.operation.operation_id
                for result in target_group.results
                if result.decision_index == identity[1] and result.operation is not None
            )
    return tuple(record for key in sorted(ids) if (record := operations[key]) is not None)
