"""Exact child source-version projection into its immutable parent delegation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, cast

from lagrange_os.common.hashing import stable_json_hash
from lagrange_os.common.operation_evidence import OperationSourceEvidence
from lagrange_os.common.serialization import from_json_dict, to_json_dict
from lagrange_os.common.time import now_iso
from lagrange_os.harness.operations.contracts import (
    OperationOutcome,
    OperationRecord,
    OperationStatus,
    OperationStatusUpdate,
    apply_operation_update,
    operation_outcome_is_authoritative,
)
from lagrange_os.harness.session.decision_groups import decision_action_id
from lagrange_os.harness.session.facts import (
    ApplyOperationUpdate,
    RunChanges,
    RunFactChanges,
    RunFactSlice,
)
from lagrange_os.harness.session.run import TERMINAL_RUN_STATUSES
from lagrange_os.runtime.runs.state.communication import DeliveryRejected
from lagrange_os.runtime.storage import contracts as storage

if TYPE_CHECKING:
    from lagrange_os.runtime.runs.state.port import RunStatePortImpl


def _child_operations(
    port: RunStatePortImpl, facts: RunFactSlice, delta: RunFactChanges
) -> tuple[OperationRecord, ...]:
    records: dict[str, OperationRecord] = {}
    query = storage.ReadOperations("all", expected_revision=facts.revision)
    while True:
        page = port._read(facts.header.run_id, query).value
        if not isinstance(page, storage.StoragePage):
            raise TypeError("Child result requires its exact canonical Operation index.")
        for item in page.items:
            if not isinstance(item, OperationRecord):
                raise TypeError("Child result requires its exact canonical Operation index.")
            records[item.ref.operation_id] = item
        if page.next_cursor is None:
            break
        query = replace(query, after=page.next_cursor)
    records.update((item.ref.operation_id, item) for item in delta.operations)
    return tuple(records.values())


def child_result_update(
    port: RunStatePortImpl,
    facts: RunFactSlice,
    delta: RunFactChanges = RunFactChanges(),
    *,
    revision: int | None = None,
) -> OperationStatusUpdate:
    """Aggregate exact direct-child facts; descendant results advance those facts layer by layer."""
    result = delta.result if delta.result_changed else facts.result
    header = delta.header or facts.header
    assert result is not None and header.parent_run_id is not None
    records = _child_operations(port, facts, delta)
    outcome: OperationOutcome
    effects = [item.outcome for item in records if item.ref.kind != "tool"]
    if any(not operation_outcome_is_authoritative(item) for item in records):
        outcome = "unknown"
    elif all(outcome == "none" for outcome in effects):
        outcome = "none"
    elif result.status == "succeeded" and all(
        outcome in {"none", "complete"} for outcome in effects
    ):
        outcome = "complete"
    else:
        outcome = "partial"
    payload = {
        "child_run_id": header.run_id,
        "status": result.status,
        "output": dict(result.output),
    }
    digest = stable_json_hash({"result": to_json_dict(result), "outcome": outcome})
    source = OperationSourceEvidence(
        header.run_id,
        facts.revision if revision is None else revision,
        digest,
        result.status,
        terminal_confirmed=True,
    )
    return OperationStatusUpdate(
        header.parent_run_id,
        header.run_id,
        "delegation",
        cast(OperationStatus, result.status),
        result=payload,
        error=result.error,
        outcome=outcome,
        updated_at=result.completed_at,
        source_evidence=source,
    )


def child_terminal_message(
    port: RunStatePortImpl, facts: RunFactSlice, delta: RunFactChanges, revision: int
) -> tuple[storage.RunOutboxMessage, ...]:
    """Persist the exact resulting child proof in the same transaction as its source."""
    header = delta.header or facts.header
    result = delta.result if delta.result_changed else facts.result
    if (
        not header.parent_run_id
        or result is None
        or result.status not in TERMINAL_RUN_STATUSES
        or not (delta.result_changed or delta.operations)
    ):
        return ()
    update = child_result_update(port, facts, delta, revision=revision)
    key = stable_json_hash({"child_terminal": header.run_id, "revision": revision})
    return (
        storage.RunOutboxMessage(
            key,
            "child_terminal",
            header.run_id,
            header.parent_run_id,
            {"update": to_json_dict(update), "trigger_action_id": header.trigger_action_id},
            trigger_action_id=header.trigger_action_id,
        ),
    )


def terminal_input(facts: RunFactSlice, message: storage.RunInboxMessage) -> RunChanges:
    """Verify the original Action edge and arbitrate its versioned child proof at the parent."""
    body = message.payload["update"]
    if not isinstance(body, Mapping):
        raise ValueError("Child result requires its typed update.")
    update = from_json_dict(body, OperationStatusUpdate)
    record = facts.operations.get(update.operation_id)
    source = update.source_evidence
    if (
        update.kind != "delegation"
        or source is None
        or source.binding_id != update.operation_id
        or update.run_id != facts.header.run_id
        or record is None
        or record.ref.kind != "delegation"
        or record.ref.target_id != update.operation_id
        or record.ref.decision_group_id is None
        or record.ref.decision_index is None
        or decision_action_id(record.ref.decision_group_id, record.ref.decision_index)
        != message.payload["trigger_action_id"]
    ):
        raise DeliveryRejected("Child terminal input differs from its original parent delegation.")
    transition = apply_operation_update(record, update)
    if transition.status == "conflict":
        raise DeliveryRejected("Child result conflicts with the parent's canonical Operation.")
    previous = record.source_evidence
    if (
        previous is not None
        and source.revision > previous.revision
        and replace(source, revision=previous.revision) == previous
        and replace(transition.record, source_evidence=previous) == record
    ):
        return RunChanges((), now_iso())
    return RunChanges((ApplyOperationUpdate(update),), now_iso())
