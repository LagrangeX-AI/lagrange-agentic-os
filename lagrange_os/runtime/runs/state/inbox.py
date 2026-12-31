"""Translate durable callback envelopes into finite Run mutations."""

from collections.abc import Mapping

from lagrange_os.common.hashing import stable_json_hash
from lagrange_os.common.operation_evidence import DeviceCloseEvidence, DeviceStopEvidence
from lagrange_os.common.serialization import from_json_dict
from lagrange_os.harness.operations.contracts import (
    OperationRecord,
    OperationRef,
    OperationStatusUpdate,
)
from lagrange_os.harness.session.facts import (
    ApplyDeviceStop,
    ApplyOperationUpdate,
    RecordDeviceQueryRead,
    RunChanges,
)
from lagrange_os.runtime.storage import contracts as storage


def callback_key(kind: str, payload: Mapping[str, object]) -> str:
    """Identify the entire callback, including the original Operation and source."""
    return stable_json_hash({"kind": kind, "payload": payload})


def callback_message(
    run_id: str, kind: str, payload: Mapping[str, object]
) -> storage.RunInboxMessage:
    """Use original callback content as its stable append identity."""
    return storage.RunInboxMessage(callback_key(kind, payload), run_id, kind, payload)


def allows_retired_device_evidence(record: OperationRecord, update: OperationStatusUpdate) -> bool:
    """Admit source watermarks on the retired original without reviving its Run or lease."""
    # A lost Submit reply can leave the terminal callback as the first source.
    # apply_operation_update checks the original identity and any prior binding.
    source = update.source_evidence
    return (
        record.ref.kind == update.kind == "device"
        and record.ref.dispatch_epoch is not None
        and update.dispatch_epoch == record.ref.dispatch_epoch
        and source is not None
        and (
            record.source_evidence is not None
            or (record.ref.status in {"pending", "unknown"} and source.terminal_confirmed is True)
        )
    )


def allows_retired_device_stop(
    record: OperationRecord,
    operation: OperationRef,
    proof: DeviceStopEvidence | DeviceCloseEvidence,
) -> bool:
    """Allow only the original native proof for a source-sealed dispatch."""
    source = record.source_evidence
    return (
        isinstance(proof, DeviceStopEvidence)
        and record.ref.dispatch_epoch is not None
        and record.ref.dispatch_epoch == operation.dispatch_epoch
        and source is not None
        and source.binding_id == proof.binding_id
        and source.revision == proof.final_revision
        and source.terminal_confirmed is True
    )


def operation_callback(entry: storage.RunInboxEntry) -> RunChanges:
    """Decode an original operation result or its separate physical Stop proof."""
    message = entry.message
    if message.kind == "device_query_read":
        payload, original = message.payload["update"], message.payload["operation"]
        if not isinstance(payload, Mapping) or not isinstance(original, Mapping):
            raise TypeError("Claimed query read requires its original update and Operation.")
        update = from_json_dict(payload, OperationStatusUpdate)
        query_operation = from_json_dict(original, OperationRef)
        if update.run_id != message.target_run_id or query_operation.run_id != update.run_id:
            raise ValueError("Query read belongs to another Run.")
        return RunChanges(
            (
                ApplyOperationUpdate(update, reject_conflict=True),
                RecordDeviceQueryRead(
                    query_operation,
                    stable_json_hash({"device_query": update.result.get("device_query")}),
                    update.source_evidence,
                ),
            ),
            entry.created_at,
        )
    if message.kind == "operation_update":
        update = from_json_dict(message.payload, OperationStatusUpdate)
        if update.run_id != message.target_run_id:
            raise ValueError("Operation input belongs to another Run.")
        return RunChanges((ApplyOperationUpdate(update),), entry.created_at)
    operation = message.payload["operation"]
    proof = message.payload["proof"]
    if not isinstance(operation, Mapping) or not isinstance(proof, Mapping):
        raise TypeError("Physical Stop input has no typed operation and proof.")
    original = from_json_dict(operation, OperationRef)
    if original.run_id != message.target_run_id:
        raise ValueError("Physical Stop input belongs to another Run.")
    bound_proof = (
        from_json_dict(proof, DeviceCloseEvidence)
        if message.kind == "close_device_stop"
        else from_json_dict(proof, DeviceStopEvidence)
    )
    return RunChanges((ApplyDeviceStop(original, bound_proof),), entry.created_at)
