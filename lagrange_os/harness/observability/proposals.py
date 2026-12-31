"""Project canonical proposal dispositions, including later finish invalidation."""

from lagrange_os.common.hashing import stable_json_hash
from lagrange_os.common.serialization import to_json_dict
from lagrange_os.harness.loop.proposal import ProposalRecord
from lagrange_os.harness.observability.diagnostics import RuntimeDiagnostics
from lagrange_os.harness.session.reporting import (
    DecisionRecord,
    execution_record_id,
)


def publish_proposal_disposition(
    diagnostics: RuntimeDiagnostics,
    run_id: str,
    record: ProposalRecord,
    *,
    previous: ProposalRecord | None = None,
) -> None:
    """Publish a committed disposition outside locks, skipping unchanged revisions.

    The first publication follows model-call finalization; later changes reuse
    the same iteration identity. RuntimeDiagnostics retains its best-effort delivery policy.
    """
    if record == previous:
        return
    if record.status == "planning":
        raise ValueError("Cannot publish an unfinished proposal disposition.")
    payload = to_json_dict(record)
    # Actual inputs and complete reports are retained by the same fact commit.
    # Diagnostics must neither duplicate them nor become their sole owner.
    payload.pop("actual_input", None)
    diagnostics.emit(run_id, "agent_proposal_disposed", payload)
    if record.status == "waited" and record.wake_token is not None and len(record.action_ids) == 1:
        diagnostics.emit(
            run_id,
            "wake_delivery",
            {
                "stage": "reservation_committed",
                "action_id": record.action_ids[0],
                "iteration_id": record.iteration_id,
                "wake_token": record.wake_token,
                "wake_due_at": record.wake_due_at,
            },
        )
    if record.status in {"rejected", "failed"} and record.error is not None:
        diagnostics.emit(
            run_id,
            "proposal_rejected",
            {
                "stage": "proposal",
                "status": record.status,
                "iteration_id": record.iteration_id,
                "error_code": record.error.code,
            },
        )


def decision_record(run_id: str, record: ProposalRecord) -> DecisionRecord:
    """Build a report exclusively from the original retained decision fact."""
    if record.actual_input is None or record.created_at is None:
        raise ValueError("Decision reporting requires the original input and source time.")
    disposition = {
        "status": record.status,
        "revision": record.disposition_revision,
        "reason_code": record.reason_code,
        "error": to_json_dict(record.error) if record.error is not None else None,
        "accepted_at": record.accepted_at,
        "action_ids": record.action_ids,
    }
    payload = {"run_id": run_id, **to_json_dict(record)}
    provenance = {
        "planning_input_revision": record.input_revision,
        "world_state_path": "/world_state",
        "run_devices_path": "/run_devices",
        "world_state_quality": record.actual_input.get("world_state_quality"),
    }
    return DecisionRecord(
        record_id=execution_record_id(f"{run_id}:decision:{record.iteration_id}", payload),
        run_id=run_id,
        decision_id=record.iteration_id,
        source_sequence=record.source_sequence,
        created_at=record.created_at,
        disposition=disposition,
        actual_input=record.actual_input,
        candidate_output=record.candidate_output,
        accepted_plan_update=record.accepted_plan_update,
        input_digest=stable_json_hash(record.actual_input),
        input_schema=record.input_schema,
        mapping_version=record.mapping_version,
        provenance=provenance,
        admitted_action_kinds=(
            tuple(decision.kind for decision in record.decisions)
            if record.status in {"accepted", "waited"} and record.action_ids
            else ()
        ),
    )
