"""Harness projection of authoritative execution records."""

from __future__ import annotations

from dataclasses import replace
from typing import Literal, Mapping

from lagrange_os.common.payloads import error_payload
from lagrange_os.common.serialization import to_json_dict
from lagrange_os.harness.loop.decision import AgentDecision
from lagrange_os.harness.operations.contracts import OperationRecord
from lagrange_os.harness.session.decision_groups import (
    DecisionGroup,
    DecisionResult,
    decision_action_id,
)
from lagrange_os.harness.session.reporting import (
    ActionRecord,
    ExecutionStatusRecord,
    execution_record_id,
)

ActionContextKey = tuple[str, str | None]


def action_record_from_facts(
    *,
    run_id: str,
    group: DecisionGroup,
    decision_index: int,
    context_key: ActionContextKey,
    operations: tuple[OperationRecord, ...] = (),
) -> ActionRecord:
    """Project exact candidate facts and original context scalars without state or World reads."""
    operations = tuple(
        record
        for record in operations
        if record.settlement_basis != "local_not_dispatched" or record.ref.kind == "delegation"
    )
    if decision_index < 0 or decision_index >= len(group.effective_decisions):
        raise ValueError("Action decision index is outside its DecisionGroup.")
    decision = group.effective_decisions[decision_index]
    result = next(
        (item for item in group.results if item.decision_index == decision_index),
        None,
    )
    action_id = decision_action_id(group.group_id, decision_index)
    status = _action_status(result)
    if result is None and decision_index in group.dispatch_started:
        status = "dispatched"
    evaluation = _evaluation_evidence(group)
    source_sequence = (
        result.source_sequence * 2
        if result is not None
        else int(decision_index in group.dispatch_started)
    ) + (group.evaluation_sequence if evaluation else 0)
    created_at = group.created_at
    record_metadata: dict[str, object] = {
        "iteration_id": context_key[0],
    }
    if result is not None and result.operation is not None:
        record_metadata["operation_id"] = result.operation.operation_id
        if result.physical_outcome_unknown and result.error is not None:
            record_metadata["dispatch_diagnostic"] = error_payload(result.error)
    # Admission fixes Action identity; governance only changes the actual request.
    parameters = group.decisions[decision_index].payload_mapping()
    if decision.kind in {"device_action", "tool_call"} and decision_index in group.dispatch_started:
        record_metadata["effective_request"] = {
            "parameters": decision.payload_mapping(),
            "timeout_s": decision.timeout_s,
        }
    resolved_device_id = context_key[1]
    action_type = _action_type(decision)
    record = ActionRecord(
        record_id=action_id,
        run_id=run_id,
        action_id=action_id,
        execution_kind=decision.kind,
        action_type=action_type,
        decision_id=group.iteration_id or context_key[0],
        device_id=resolved_device_id,
        parameters=parameters,
        status=status,
        created_at=created_at,
        source_sequence=source_sequence,
        updated_at=result.updated_at if result is not None else created_at,
        finished_at=result.finished_at if result is not None and status != "dispatched" else None,
        operations=operations,
        evaluation=evaluation,
        not_dispatched=result.not_dispatched if result is not None else False,
        result=dict(result.result) if result is not None else {},
        error=result.error if result is not None and status != "dispatched" else None,
        metadata=record_metadata,
    )

    payload = to_json_dict(record)
    del payload["record_id"]
    payload["error"] = error_payload(record.error)
    return replace(record, record_id=execution_record_id(action_id, payload))


def _evaluation_evidence(group: DecisionGroup) -> Mapping[str, object] | None:
    """Project original evaluation evidence; a retained digest is only a local summary."""
    keys = ("evaluation_input", "completion", "timeout", "invalidation")
    return group.evaluation if any(key in group.evaluation for key in keys) else None


def run_started_record(
    *,
    run_id: str,
    source_sequence: int,
    created_at: str,
    metadata: Mapping[str, object] | None = None,
) -> ExecutionStatusRecord:
    """Preserve the original identity of the running gate; lifecycle owns results."""
    record_metadata = dict(metadata or {})
    payload: dict[str, object] = {
        "run_id": run_id,
        "target_kind": "run",
        "target_id": run_id,
        "source_sequence": source_sequence,
        "created_at": created_at,
        "status": "running",
        "error": error_payload(None),
        "metadata": record_metadata,
    }
    return ExecutionStatusRecord(
        record_id=execution_record_id(f"run:{run_id}", payload),
        run_id=run_id,
        target_kind="run",
        target_id=run_id,
        source_sequence=source_sequence,
        created_at=created_at,
        status="running",
        metadata=record_metadata,
    )


def _action_status(
    result: DecisionResult | None,
) -> Literal["accepted", "dispatched", "executing", "completed", "failed", "cancelled"]:
    if result is None:
        return "accepted"
    if result.physical_outcome_unknown:
        return "dispatched"
    if result.operation is not None and result.operation.status == "cancelled":
        return "cancelled"
    if result.status == "pending":
        return "executing"
    if result.status == "succeeded":
        return "completed"
    return "failed"


def _action_type(decision: AgentDecision) -> str:
    payload = decision.payload_mapping()
    field = {
        "device_action": "capability",
        "tool_call": "tool_name",
        "delegate": "sub_agent",
    }.get(decision.kind)
    if field is None:
        return decision.kind
    value = payload.get(field)
    if not isinstance(value, str) or not value:
        raise ValueError(f"AgentDecision({decision.kind}) has no Action type.")
    return value
