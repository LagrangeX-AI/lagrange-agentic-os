"""Private helpers shared by the Runtime device bridge adapters."""

from __future__ import annotations

from collections.abc import Mapping
from itertools import islice

from lagrange_os.common.errors import StructuredError
from lagrange_os.device_api.contracts import CapabilityResult
from lagrange_os.device_api.execution import CapabilityRemoteRejection
from lagrange_os.harness.devices.interfaces import (
    RuntimeDeviceResolveRequest,
    RuntimeDeviceResolveResult,
)
from lagrange_os.harness.operations.contracts import (
    OperationRef,
    OperationStatusUpdate,
)
from lagrange_os.harness.operations.runtime import (
    operation_status_from_device_state,
)


def _resolve_error(
    request: RuntimeDeviceResolveRequest,
    code: str,
    message: str,
    *,
    rejections: Mapping[str, str] | None = None,
) -> RuntimeDeviceResolveResult:
    """Build a structured Device resolution error response."""

    details: dict[str, object] = {
        "required_capabilities": request.required_capabilities,
        "device_id": request.device_id,
    }
    if rejections is not None:
        details["rejections"] = dict(islice(rejections.items(), 16))
        if len(rejections) > 16:
            details["rejections_omitted"] = len(rejections) - 16
    return RuntimeDeviceResolveResult(
        success=False,
        error=StructuredError(
            code=code,
            message=message,
            source="runtime_device_bridge",
            details=details,
        ),
    )


def _operation_status_update_from_device_result(
    result: CapabilityResult,
    *,
    operation: OperationRef,
) -> OperationStatusUpdate:
    """Translate a Device result into a Runtime Operation update."""

    status = operation_status_from_device_state(result.state)
    if (
        result.state == "timed_out"
        and result.outcome == "none"
        and result.source_evidence is not None
        and result.source_evidence.terminal_confirmed is True
        and result.source_evidence.no_physical_effect is True
    ):
        # The original provider ended its wait. A local RPC timeout has no such proof.
        status = "failed"
    return OperationStatusUpdate(
        run_id=operation.run_id,
        operation_id=operation.operation_id,
        kind=operation.kind,
        status=status,
        result=dict(result.result),
        progress=dict(result.progress),
        error=result.error,
        outcome=result.outcome,
        stop_confirmed=result.stop_confirmed,
        source_evidence=result.source_evidence,
        dispatch_epoch=operation.dispatch_epoch,
        updated_at=result.updated_at,
        remote_not_accepted=isinstance(result, CapabilityRemoteRejection),
    )
