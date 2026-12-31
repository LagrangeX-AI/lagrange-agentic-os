"""Original execution uncertainty and retained physical stop normalization."""

from __future__ import annotations

from typing import TYPE_CHECKING

from lagrange_os.common.hashing import stable_json_hash
from lagrange_os.common.serialization import to_json_dict
from lagrange_os.common.time import now_iso
from lagrange_os.harness.operations.contracts import (
    OperationRecord,
    OperationStatusUpdate,
    operation_execution_is_stopped,
    operation_requires_settlement,
    requested_failure_response,
)
from lagrange_os.runtime.anomalies.routes import affected_operation_bindings
from lagrange_os.runtime.recovery.isolation import released_operation
from lagrange_os.runtime.recovery.scope import RecoveryEvidence

if TYPE_CHECKING:
    from lagrange_os.runtime.control import RuntimeControl
    from lagrange_os.runtime.facade.agent_runtime import AgentRuntime


def observe_uncertain_records(runtime: AgentRuntime, records: tuple[OperationRecord, ...]) -> None:
    """Notify actual safety owners after the committed uncertainty has sealed admission."""
    from lagrange_os.runtime.operations.cancellation import request_stop

    for root in contain_uncertain_records(runtime._control, records):
        request_stop(
            runtime,
            root,
            reason="Original physical execution has unresolved stopping or effects.",
            recovery_generation=runtime._control.snapshot(root).generation,
        )
        runtime._recovery.submit(root)


def publish_execution_controls(
    control: RuntimeControl, records: tuple[OperationRecord, ...]
) -> None:
    """Publish Stop and dispatch eligibility before releasing the confirmed commit's barrier."""
    for record in records:
        ref = record.ref
        if control.hooks is not None and ref.kind in {"tool", "device"}:
            control.hooks.operation(
                ref.run_id, ref.operation_id, stopped=operation_execution_is_stopped(record)
            )
        if (
            ref.kind == "human_task"
            and record.settlement_basis == "provider"
            and ref.status in {"succeeded", "failed", "cancelled"}
        ):
            control.calls.confirm_verification_result(
                ref.run_id,
                ref.operation_id,
                effect_answer=(
                    ref.operation_name == "effect_verification"
                    and ref.target_id == ref.idempotency_key
                    and ref.status == "succeeded"
                ),
            )
    contain_uncertain_records(control, records)


def contain_uncertain_records(
    control: RuntimeControl, records: tuple[OperationRecord, ...]
) -> tuple[str, ...]:
    """Seal confirmed uncertain executions before releasing their commit barriers.

    This performs only domain classification and short local Control operations;
    external Stop and reconciliation notifications follow outside the commit path.
    """
    roots: dict[str, None] = {}
    for record in records:
        ref = record.ref
        responding = requested_failure_response(record) is not None
        if ref.device_id is None or not (
            operation_requires_settlement(record) or responding and ref.status == "pending"
        ):
            continue
        if released_operation(record, control.devices.released_isolations):
            continue
        control.incoming.contain_execution(
            ref.run_id,
            ref.operation_id,
            device_id=ref.device_id,
            dispatch_epoch=ref.dispatch_epoch,
            source_digest=stable_json_hash(to_json_dict(record)),
            app_responding=responding,
        )
        if not responding:
            roots[control.snapshot(ref.run_id).root_run_id] = None
    return tuple(roots)


def normalize_retained_stops(runtime: AgentRuntime, evidence: RecoveryEvidence) -> bool:
    """Pending plus retained stop proof becomes explicit unknown; no provider success is
    invented.
    """
    from lagrange_os.runtime.operations.status_updates import commit_retained_operation_stop

    changed = False
    affected = {
        (run_id, operation_id)
        for run_id, operation_id, _, _ in affected_operation_bindings(evidence.facts)
    }
    affected.update(
        (call.ticket.run_id, call.request.operation_id)
        for call in runtime._control.calls.invocations(evidence.root_run_id)
        if call.sealed and call.request.operation_id is not None
    )
    for record in evidence.records:
        if (
            (record.ref.run_id, record.ref.operation_id) not in affected
            or record.ref.device_id is None
            or record.ref.status != "pending"
            or not record.stop_confirmed
        ):
            continue
        ref = record.ref
        receipt = commit_retained_operation_stop(
            runtime,
            OperationStatusUpdate(
                ref.run_id,
                ref.operation_id,
                ref.kind,
                ref.status,
                dispatch_epoch=ref.dispatch_epoch,
                idempotency_key=ref.idempotency_key,
                updated_at=now_iso(),
            ),
            generation=evidence.generation,
        )
        changed = changed or receipt.changed
    return changed
