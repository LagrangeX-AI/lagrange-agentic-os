"""Diagnostics and status vocabulary for already accepted Operations."""

from typing import Mapping

from lagrange_os.common.errors import StructuredError
from lagrange_os.common.payloads import runtime_error
from lagrange_os.harness.observability.diagnostics import RuntimeDiagnostics
from lagrange_os.harness.operations.contracts import (
    OperationRecord,
    OperationRef,
    OperationStatus,
    operation_record_payload,
)
from lagrange_os.harness.session.decision_groups import operation_control_action_id


def emit_started_operation(
    *, operation: OperationRef, diagnostics: RuntimeDiagnostics
) -> StructuredError | None:
    """Publish diagnostics for an already committed start without registering facts."""
    try:
        payload: dict[str, object] = {
            "operation_id": operation.operation_id,
            "kind": operation.kind,
            "status": operation.status,
            "operation_name": operation.operation_name,
            "target_id": operation.target_id,
        }
        if operation.decision_group_id is not None:
            payload["group_id"] = operation.decision_group_id
        if operation.decision_index is not None:
            payload["decision_index"] = operation.decision_index
        diagnostics.emit(operation.run_id, "operation_started", payload)
    except Exception:
        return runtime_error(
            "operation.start_failed",
            f"Failed to record accepted operation: {operation.operation_id}",
        )
    return None


def emit_operation_receipt(diagnostics: RuntimeDiagnostics, record: OperationRecord) -> None:
    """Correlate the confirmed settlement with its original public business Action."""
    payload = operation_record_payload(record)
    payload["action_id"] = operation_control_action_id(record.ref, record.ref.run_id)
    if record.error is not None:
        payload["error_code"] = record.error.code
    diagnostics.emit(record.ref.run_id, operation_event_type(record.ref.status), payload)


def operation_status_from_device_state(state: str) -> OperationStatus:
    """Map device result states to canonical operation settlement states."""

    mapping: dict[str, OperationStatus] = {
        "pending": "pending",
        "submitted": "pending",
        "accepted": "pending",
        "running": "pending",
        "waiting": "pending",
        "succeeded": "succeeded",
        "failed": "failed",
        "cancelled": "cancelled",
        "timed_out": "unknown",
        "unknown": "unknown",
    }
    return mapping.get(state, "failed")


def operation_event_type(status: OperationStatus) -> str:
    if status == "pending":
        return "operation_progressed"
    if status == "succeeded":
        return "operation_succeeded"
    if status == "unknown":
        return "operation_unknown"
    if status == "cancelled":
        return "operation_cancelled"
    return "operation_failed"


def device_status_payload(status: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "operation_id": str(getattr(status, "operation_id", "")),
        "capability": str(getattr(status, "capability", "")),
        "state": str(getattr(status, "state", "")),
    }
    progress = getattr(status, "progress", {})
    if isinstance(progress, Mapping) and progress:
        payload["progress"] = dict(progress)
    return payload
