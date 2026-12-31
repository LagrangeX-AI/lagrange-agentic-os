"""Original device result acceptance and actual resource use through RuntimeControl."""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, Iterator, Literal

from lagrange_os.harness.operations.contracts import (
    OperationRecord,
    OperationRef,
    OperationStatusUpdate,
)
from lagrange_os.harness.operations.results import OperationResultReceipt
from lagrange_os.runtime.contracts.errors import RuntimeContractError
from lagrange_os.runtime.operations.invocations import (
    BoundOperationReporter,
    InvocationOwner,
    notify_invocation_return,
)

if TYPE_CHECKING:
    from lagrange_os.runtime.facade.agent_runtime import AgentRuntime


def read_device_record(runtime: AgentRuntime, operation: OperationRef) -> OperationRecord:
    """Read the already registered original physical Operation."""
    record = runtime._state_port.read_operation(operation.run_id, operation.operation_id)
    if record is None:
        raise RuntimeContractError(
            "runtime.operation.not_pending", "Original Operation record is unavailable."
        )
    return record


def accept_device_update(
    runtime: AgentRuntime, update: OperationStatusUpdate
) -> OperationResultReceipt:
    """Append results from the issued device context, including stopped originals."""
    from lagrange_os.runtime.operations.status_updates import report_operation_status

    original = next(
        (
            item
            for item in runtime._control.calls.invocations()
            if item.request.run_id == update.run_id
            and item.request.operation_id == update.operation_id
            and item.request.dispatch_epoch == update.dispatch_epoch
        ),
        None,
    )
    if original is None:
        return report_operation_status(runtime, update, bound_device=True)
    owner = original.request.control_handle
    if not isinstance(owner, InvocationOwner) or owner.operation is None:
        raise RuntimeContractError(
            "runtime.operation.binding_conflict",
            "Physical result lost its original invocation binding.",
        )
    BoundOperationReporter(runtime, owner.operation, original.ticket.call_id).validate_identity(
        update
    )
    return report_operation_status(
        runtime, update, call_id=original.ticket.call_id, bound_device=True
    )


@contextmanager
def device_operation_io_scope(
    runtime: AgentRuntime, operation: OperationRef, purpose: Literal["read", "observation"]
) -> Iterator[bool]:
    """Use the original physical resources without creating another business invocation."""
    original = next(
        (
            item
            for item in runtime._control.calls.invocations(operation.run_id)
            if item.request.run_id == operation.run_id
            and item.request.kind == "invoke"
            and item.request.operation_id == operation.operation_id
            and item.request.device_id == operation.device_id
            and item.request.dispatch_epoch == operation.dispatch_epoch
        ),
        None,
    )
    if original is None or not original.dispatched or original.sealed:
        yield False
        return

    def require_current_read() -> None:
        current = runtime._control.snapshot(operation.run_id)
        if (
            current.generation != original.ticket.generation
            or current.blocked
            or current.closing
            or operation.device_id in current.fenced_device_ids
        ):
            raise RuntimeContractError(
                "device.context.revoked", "Original device callback read authority was revoked."
            )

    ids = original.request.resource_ids
    use = runtime._control.resources.acquire_resources(ids, run_id=operation.run_id)
    try:
        require_current_read()
        yield True
        # I/O may have outlived a cutoff. Its actual user still exits normally,
        # but the revoked callback must not expose the resulting stale value.
        if purpose == "read":
            require_current_read()
    finally:
        runtime._control.resources.release_resources(use)
        notify_invocation_return(runtime, operation.run_id)
